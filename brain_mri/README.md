# Brain MRI Registration — TransMorph2D

## Overview
Implementation of TransMorph2D for unsupervised 2D brain MRI registration. The model learns a deformation field to align a moving MRI image with a fixed reference image.

## Dataset
- 1,657 training image pairs
- 90/10 training-validation split (1,491/166)
- 40 held-out registration test pairs with segmentation masks
- Original dimensions: 100 × 76
- Model input: 128 × 128 (zero-padded)

## Implementation
- Architecture: TransMorph2D (Swin Transformer-based)
- Framework: PyTorch
- Loss: MSE + 0.1 × gradient smoothness
- Optimizer: Adam, learning rate 1e-4
- Batch size: 4
- Training: 2 epochs
- Hardware: Apple Silicon MPS

## Usage
From the repository root:

```bash
python brain_mri/train.py
python brain_mri/evaluate.py
python brain_mri/visualize_registration.py
```

## Results
Evaluated on 40 held-out registration pairs.

| Metric | Before | After |
|--------|--------|-------|
| Mean Dice | 0.6413 | 0.7779 |
| Mean Hausdorff (px) | 4.7487 | 4.2706 |

- Dice improvement: +0.1367 (40/40 pairs improved)
- Hausdorff improvement: +0.4781 px (35/40 improved)
- Mean Jacobian determinant: 0.9999
- Non-positive Jacobian: approximately 0.10%

## Files
- `dataset.py` — MRI preprocessing and dataset loading
- `train.py` — Model training and checkpointing
- `evaluate.py` — Dice, Hausdorff, and Jacobian evaluation
- `visualize_registration.py` — Registration visualizations

## Notes
- Dataset channels are provisionally treated as moving (0) and fixed (1).
- Dice is calculated using anatomical segmentation labels 1–4.
- Results reflect a preliminary 2-epoch baseline.
