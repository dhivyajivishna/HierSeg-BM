import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

def stain_channels(rgb, eps=1e-6):
    # Generic OD projections only. Replace with validated MGG stain vectors/procedure.
    od=-torch.log(rgb.clamp(eps,1.))
    a=.65*od[:,0:1]+.70*od[:,2:3]
    b=.75*od[:,1:2]+.25*od[:,0:1]
    z=torch.cat([a,b],1)
    lo=z.amin((2,3),keepdim=True); hi=z.amax((2,3),keepdim=True)
    return (z-lo)/(hi-lo+eps)

class CrossAttention(nn.Module):
    def __init__(self,c=768,h=8):
        super().__init__()
        self.attn=nn.MultiheadAttention(c,h,batch_first=True)
        self.gate=nn.Sequential(nn.Conv2d(2*c,c,1),nn.Sigmoid())
        self.norm=nn.BatchNorm2d(c)
    def forward(self,a,b):
        B,C,H,W=a.shape
        q=a.flatten(2).transpose(1,2); kv=b.flatten(2).transpose(1,2)
        y=self.attn(q,kv,kv,need_weights=False)[0].transpose(1,2).reshape(B,C,H,W)
        g=self.gate(torch.cat([a,y],1))
        return self.norm(a+g*y)

class Block(nn.Module):
    def __init__(self,a,b):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.GELU(),
                               nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.GELU())
    def forward(self,x): return self.net(x)

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.b1=Block(770,384); self.b2=Block(384,192)
        self.b3=Block(192,96); self.b4=Block(96,48); self.out=nn.Conv2d(48,3,1)
    def forward(self,f,s,size):
        x=F.interpolate(f,scale_factor=2,mode="bilinear",align_corners=False)
        x=self.b1(torch.cat([x,F.interpolate(s,size=x.shape[-2:],mode="bilinear",align_corners=False)],1))
        for block in [self.b2,self.b3,self.b4]:
            x=F.interpolate(x,scale_factor=2,mode="bilinear",align_corners=False); x=block(x)
        return self.out(F.interpolate(x,size=size,mode="bilinear",align_corners=False))

class ContourRefinementProxy(nn.Module):
    # Replace with exact contour-node GNN, offset prediction and soft rasteriser.
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(2,32,3,padding=1),nn.GELU(),nn.Conv2d(32,2,3,padding=1))
    def forward(self,x): return x+self.net(x)

class PrototypeClassifier(nn.Module):
    def __init__(self, nclasses=21, nlineages=0, nmaturation=0):
        super().__init__()
        self.morph=nn.Sequential(nn.Linear(768,256),nn.GELU(),nn.Dropout(.2))
        self.stain=nn.Sequential(nn.Linear(2,64),nn.GELU())
        self.fuse=nn.Sequential(nn.Linear(320,256),nn.GELU(),nn.Dropout(.2))
        self.cell=nn.Linear(256,nclasses)
        self.lineage=nn.Linear(256,nlineages) if nlineages else None
        self.maturation=nn.Linear(256,nmaturation) if nmaturation else None
        self.register_buffer("prototypes",torch.zeros(nclasses,256))
        self.register_buffer("ready",torch.zeros(nclasses,dtype=torch.bool))
    def forward(self,f,s):
        z=self.fuse(torch.cat([self.morph(f),self.stain(F.adaptive_avg_pool2d(s,1).flatten(1))],1))
        out={"embedding":z,"cell_logits":self.cell(z)}
        if self.lineage is not None: out["lineage_logits"]=self.lineage(z)
        if self.maturation is not None: out["maturation_logits"]=self.maturation(z)
        return out
    @torch.no_grad()
    def update(self,z,y,m=.99):
        for c in y.unique():
            i=int(c); mu=z[y==c].mean(0)
            if self.ready[i]: self.prototypes[i].mul_(m).add_(mu,alpha=1-m)
            else: self.prototypes[i].copy_(mu); self.ready[i]=True

class HierSegBM(nn.Module):
    def __init__(self,nclasses=21,nlineages=0,nmaturation=0,pretrained=True):
        super().__init__()
        self.cn=timm.create_model("convnext_tiny",pretrained=pretrained,features_only=True,out_indices=(3,))
        self.sw=timm.create_model("swin_tiny_patch4_window7_224",pretrained=pretrained,features_only=True,out_indices=(3,))
        self.p1=nn.Conv2d(self.cn.feature_info.channels()[-1],768,1)
        self.p2=nn.Conv2d(self.sw.feature_info.channels()[-1],768,1)
        self.fuse=CrossAttention()
        self.decoder=Decoder(); self.contour=ContourRefinementProxy()
        self.classifier=PrototypeClassifier(nclasses,nlineages,nmaturation)
        self.evidence=nn.Linear(256,nclasses)
    def forward(self,x):
        s=stain_channels(x)
        a=self.p1(self.cn(x)[-1]); b=self.p2(self.sw(x)[-1])
        b=F.interpolate(b,size=a.shape[-2:],mode="bilinear",align_corners=False)
        f=self.fuse(a,b)
        seg=self.decoder(f,s,x.shape[-2:])
        seg=torch.cat([seg[:,:1],self.contour(seg[:,1:])],1)
        masks=seg.softmax(1)
        region=F.interpolate((masks[:,1:2]+masks[:,2:3]).clamp(0,1),size=f.shape[-2:],mode="bilinear",align_corners=False)
        pooled=(f*region).sum((2,3))/region.sum((2,3)).clamp_min(1e-6)
        cls=self.classifier(pooled,s)
        ev=F.softplus(self.evidence(cls["embedding"]))
        alpha=ev+1
        cls.update({"seg_logits":seg,"evidence":ev,"alpha":alpha,
                    "probs":alpha/alpha.sum(1,keepdim=True),
                    "uncertainty":alpha.shape[1]/alpha.sum(1)})
        return cls
