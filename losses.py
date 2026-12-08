import torch
import torch.nn.functional as F

def seg_loss(logits,nucleus,cytoplasm,valid):
    if not valid.any(): return logits.sum()*0
    target=torch.stack([torch.zeros_like(nucleus[valid]),nucleus[valid],cytoplasm[valid]],1).argmax(1)
    ce=F.cross_entropy(logits[valid],target)
    p=logits[valid].softmax(1)[:,1:]
    t=torch.stack([nucleus[valid],cytoplasm[valid]],1)
    inter=(p*t).sum((2,3)); den=p.sum((2,3))+t.sum((2,3))
    return ce+(1-(2*inter+1e-6)/(den+1e-6)).mean()
def contrastive(z,y,temp=.07):
    z=F.normalize(z,dim=1); sim=z@z.T/temp
    sim.fill_diagonal_(-1e9); pos=y[:,None].eq(y[None,:]); pos.fill_diagonal_(False)
    lp=sim-torch.logsumexp(sim,1,keepdim=True); n=pos.sum(1); ok=n>0
    return -(lp*pos).sum(1)[ok].div(n[ok]).mean() if ok.any() else z.sum()*0
def evidential(alpha,y,weight=1e-3):
    k=alpha.shape[1]; one=F.one_hot(y,k).float(); s=alpha.sum(1,keepdim=True)
    mse=((one-alpha/s)**2).sum(1).mean()
    a=one+(1-one)*alpha
    sa=a.sum(1,keepdim=True)
    kl=(torch.lgamma(sa)-torch.lgamma(a).sum(1,keepdim=True)
        -torch.lgamma(torch.tensor(float(k),device=a.device))
        +((a-1)*(torch.digamma(a)-torch.digamma(sa))).sum(1,keepdim=True)).mean()
    return mse+weight*kl
