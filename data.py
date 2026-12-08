from pathlib import Path
import pandas as pd, numpy as np, torch
from torch.utils.data import Dataset
from PIL import Image

class BoneMarrowDataset(Dataset):
    """CSV columns: image,label,nucleus_mask,cytoplasm_mask. Blank masks are allowed."""
    def __init__(self, csv_file, image_root, image_size=224):
        self.df = pd.read_csv(csv_file); self.root = Path(image_root); self.size=image_size
    def __len__(self): return len(self.df)
    def path(self, x):
        p=Path(str(x)); return p if p.is_absolute() else self.root/p
    def __getitem__(self, i):
        r=self.df.iloc[i]
        im=Image.open(self.path(r.image)).convert("RGB").resize((self.size,self.size))
        x=torch.from_numpy(np.asarray(im).copy()).permute(2,0,1).float()/255.
        masks=[]; valid=True
        for key in ["nucleus_mask","cytoplasm_mask"]:
            v=r[key] if key in r.index else None
            if v is None or pd.isna(v) or str(v).strip()=="":
                valid=False; masks.append(torch.zeros(self.size,self.size))
            else:
                m=Image.open(self.path(v)).convert("L").resize((self.size,self.size),Image.Resampling.NEAREST)
                masks.append(torch.from_numpy((np.asarray(m)>0).astype("float32")))
        return {"image":x,"label":torch.tensor(int(r.label)),
                "nucleus":masks[0],"cytoplasm":masks[1],
                "has_masks":torch.tensor(valid)}
