# MNIST Registration — TransMorph2D (tested on Quick Draw)

## Overview
Standard TransMorph2D trained for unsupervised registration on MNIST digits, then tested on Google Quick Draw sketches it has never seen. This measures how well registration learned on one kind of line drawing transfers to another.

## Dataset
- **Training/validation:** 187 MNIST digits (`datasets/mnist/<digit>_affined/type <n>/*.png`), split 80/20 (149/38)
- **Test:** all 100 Quick Draw images (`datasets/google_quickdraw/<category>/*.png`), none used in training
- Original dimensions: 64 × 64
- Model input: 128 × 128 (resized)
- Each pair: fixed = original image; moving = the same image after a random rotation (±15°) and translation (±10 px), seeded per image so pairs are reproducible
- The same transformation is used for training and test images

## Implementation
- Architecture: standard TransMorph2D (`TransMorph code/RaFD/TransMorph2D`, `get_2DTransMorph_config`). The `TransMorph code/TransMorph` folder holds the same model in 3D only.
- Framework: PyTorch
- Loss: MSE + 0.1 × gradient smoothness (L2)
- Optimizer: Adam, learning rate 1e-4
- Batch size: 4
- Training: 2 epochs
- Device: CUDA, then Apple MPS, then CPU, whichever is available

## Usage
From the repository root:

```bash
python mnist/dataset.py    # check the data loads
python mnist/train.py      # saves mnist/checkpoints/transmorph_epoch_{1,2}.pth
python mnist/evaluate.py   # tests epoch 2 on Quick Draw
```

## Results
Trained on CPU (about 3 minutes). Training loss went from 0.0574 to 0.0495 and validation loss from 0.0483 to 0.0396 over 2 epochs.

Tested on 100 Quick Draw pairs:

| Metric | Before | After |
|--------|--------|-------|
| Mean MSE | 0.084937 | 0.067125 |
| Mean Dice | 0.3514 | 0.4313 |
| Mean Hausdorff (px) | 13.6153 | 13.5229 |

- MSE reduction: 21.0% (100/100 pairs improved)
- Dice improvement: +0.0799 (100/100 improved)
- Hausdorff: essentially unchanged (49/100 improved)
- Mean Jacobian determinant: 1.0011
- Non-positive Jacobian: 0.00%

## Files
- `dataset.py` — synthetic affine pairs for MNIST (train/val) and Quick Draw (test)
- `train.py` — model training and checkpointing
- `evaluate.py` — MSE, Dice, Hausdorff and Jacobian evaluation on Quick Draw

## Notes
- Dice and Hausdorff use binary foreground masks (pixels > 0.5), not anatomical labels.
- Results are a preliminary 2-epoch baseline.
