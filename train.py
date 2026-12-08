import argparse, yaml, torch, random, numpy as np
from pathlib import Path
from torch.utils.data import DataLoader
from hierseg.data import BoneMarrowDataset
from hierseg.model import HierSegBM
from hierseg.losses import seg_loss,contrastive,evidential

def main(path):
 c=yaml.safe_load(open(path)); random.seed(c["seed"]); np.random.seed(c["seed"]); torch.manual_seed(c["seed"])
 d=c["data"]; dev="cuda" if torch.cuda.is_available() else "cpu"
 def loader(csv,shuffle):
  ds=BoneMarrowDataset(csv,d["image_root"],c["image_size"])
  return DataLoader(ds,batch_size=c["batch_size"],shuffle=shuffle,num_workers=c["num_workers"])
 tr=loader(d["train_csv"],True); va=loader(d["validation_csv"],False)
 model=HierSegBM(c["num_classes"],c["num_lineages"],c["num_maturation"]).to(dev)
 opt=torch.optim.AdamW(model.parameters(),lr=c["learning_rate"],weight_decay=c["weight_decay"])
 Path("checkpoints").mkdir(exist_ok=True); best=float("inf"); patience=0
 for ep in range(c["epochs"]):
  model.train(); total=0
  for b in tr:
   x=b["image"].to(dev); y=b["label"].to(dev); n=b["nucleus"].to(dev); cy=b["cytoplasm"].to(dev); valid=b["has_masks"].to(dev)
   o=model(x)
   ls=seg_loss(o["seg_logits"],n,cy,valid); lc=torch.nn.functional.cross_entropy(o["cell_logits"],y)
   lcon=contrastive(o["embedding"],y,c["temperature"]); lev=evidential(o["alpha"],y,c["evidence_kl_weight"])
   loss=ls+lc+lcon+lev
   opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5); opt.step()
   model.classifier.update(o["embedding"].detach(),y,c["prototype_momentum"]); total+=loss.item()
  model.eval(); v=0
  with torch.no_grad():
   for b in va:
    x=b["image"].to(dev); y=b["label"].to(dev); o=model(x)
    v+=torch.nn.functional.cross_entropy(o["cell_logits"],y).item()
  v/=max(1,len(va)); print(f"epoch {ep+1}: train={total/max(1,len(tr)):.4f}, val_cls={v:.4f}")
  if v<best:
   best=v; patience=0; torch.save({"model":model.state_dict(),"config":c},"checkpoints/best.pt")
  else:
   patience+=1
   if patience>=c["early_stopping_patience"]: break
if __name__=="__main__":
 p=argparse.ArgumentParser(); p.add_argument("--config",default="configs/default.yaml"); main(p.parse_args().config)
