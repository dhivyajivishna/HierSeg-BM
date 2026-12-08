# HierSeg-BM PyTorch implementation scaffold

This code is a research scaffold aligned with the methodology described in the manuscript. It is **not a verified reproduction** of the reported metrics.

## Components
- ConvNeXt-T and Swin-T encoders (`timm`)
- Gated cross-attention fusion
- Stain-conditioned segmentation decoder
- Nucleus/cytoplasm mask outputs and differentiable region-weighted pooling
- Cell, optional lineage and maturation classification heads
- EMA class prototype memory
- Evidential Dirichlet output and KL-regularised evidential loss
- Training/evaluation scripts

## Data CSV format
`image,label,nucleus_mask,cytoplasm_mask`
Paths are relative to `image_root` or absolute. Leave both mask columns blank for images without segmentation annotations. Use separate train, validation and test CSVs. Follow the manuscript's image-level split unless valid patient identifiers become available.

## Install and run
```bash
python -m venv .venv
# activate environment
pip install -r requirements.txt
python scripts/train.py --config configs/default.yaml
python scripts/evaluate.py --config configs/default.yaml --checkpoint checkpoints/best.pt
```

Dataset DOI: https://doi.org/10.7937/TCIA.AXH3-T579

Do not upload original TCIA images. Check redistribution permissions for derived masks. Add the final publication citation and Zenodo DOI after archiving a release.
