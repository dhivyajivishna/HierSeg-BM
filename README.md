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

## Required work before publication as an exact implementation
1. Replace the generic optical-density projections in `stain_channels()` with the actual MGG stain decomposition and stain vectors. These projections are not validated MGG stain vectors.
2. Replace `ContourRefinementProxy` with the manuscript's exact vertex-based GNN active contour, graph construction, offset prediction and differentiable soft rasteriser.
3. Supply verified class-to-lineage and class-to-maturation mappings; implement the exact hierarchy-level prototype banks and losses used in the experiments.
4. Verify that the soft-mask gradient path in this code matches the actual training implementation.
5. Replace all YAML defaults with the actual experimental hyperparameters, random seeds and software/hardware versions.
6. Add the genuine pixel-level annotation subset. Original TCIA class labels are not pixel masks.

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
