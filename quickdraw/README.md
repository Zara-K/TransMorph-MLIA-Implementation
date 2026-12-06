# Google Quick, Draw! Registration — TransMorph2D

## Overview
Implementation of TransMorph2D for unsupervised registration of hand-drawn sketches using synthetic affine transformations.

## Dataset
- 100 grayscale PNG images across 5 categories:
  circle, envelope, moon, t-shirt, triangle
- Training/validation split: 80/20
- Original dimensions: 64 × 64
- Model input: 128 × 128 (resized)
- Moving images generated using random rotations (±15°) and translations (±10 px)
- Fixed images are the original drawings

## Implementation
- Architecture: TransMorph2D
- Framework: PyTorch
- Loss: MSE + 0.1 × gradient smoothness
- Optimizer: Adam, learning rate 1e-4
- Batch size: 4
- Training: 2 epochs
- Hardware: Apple Silicon MPS

## Usage
From the repository root:

```bash
python quickdraw/dataset.py
python quickdraw/train.py
python quickdraw/evaluate.py
```

## Results
Evaluated on 20 validation pairs.

| Metric | Before | After |
|--------|--------|-------|
| Mean MSE | 0.080155 | 0.070060 |
| Mean Dice | 0.3830 | 0.4051 |
| Mean Hausdorff (px) | 12.5568 | 12.6260 |

- MSE reduction: 12.6% (20/20 pairs improved)
- Dice improvement: +0.0221 (20/20 improved)
- Hausdorff: slightly worsened (5/20 improved)
- Mean Jacobian determinant: 1.0009
- Non-positive Jacobian: 0.00%

## Files
- `dataset.py` — Dataset loading and synthetic pair generation
- `train.py` — Model training and checkpointing
- `evaluate.py` — MSE, Dice, Hausdorff, and Jacobian evaluation

## Remaining Work
- [ ] Implement registration visualization
- [ ] Evaluate additional training configurations
- [ ] Add independent test-set evaluation

## Notes
- Dice uses thresholded binary foreground masks, not anatomical segmentation.
- Results are preliminary validation metrics.
- Hausdorff distance does not improve despite lower MSE and higher Dice.
