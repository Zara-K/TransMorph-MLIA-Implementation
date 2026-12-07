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
python mnist/dataset.py                  # check the data loads
python mnist/train.py                    # saves mnist/checkpoints/transmorph_epoch_{1,2}.pth
python mnist/evaluate.py                 # evaluates MNIST validation and Quick Draw test
python mnist/visualize_registration.py   # generates 4 visualizations per dataset
```

## Results
Trained on CPU (about 3 minutes). Training loss went from 0.0574 to 0.0495 and validation loss from 0.0483 to 0.0396 over 2 epochs.

Evaluated the MNIST-trained model on 38 MNIST validation pairs and 100 unseen Quick Draw pairs:

| Metric | MNIST Before | MNIST After | Quick Draw Before | Quick Draw After |
|--------|--------------|-------------|-------------------|------------------|
| Mean MSE | 0.054482 | 0.038336 | 0.084937 | 0.065908 |
| Mean Dice | 0.559821 | 0.670459 | 0.351361 | 0.434555 |
| Mean Hausdorff (px) | 12.389948 | 12.178932 | 13.615318 | 13.717785 |

| Transformation metric | MNIST | Quick Draw |
|-----------------------|-------|------------|
| Mean Jacobian determinant | 1.0001 | 1.0007 |
| Non-positive Jacobian | 0.14% | 0.07% |

- **MNIST:** MSE reduction of 29.6% and Dice improvement of +0.1106 (38/38 pairs improved for both).
- **Quick Draw:** MSE reduction of 22.4% and Dice improvement of +0.0832 (100/100 pairs improved for both).
- **Hausdorff:** Slight improvement on MNIST (21/38 improved), but slight deterioration on Quick Draw (36/100 improved).
- **Generalization:** The model improves registration on unseen Quick Draw images, although performance is lower than on MNIST.

## Visualization
Four representative examples were generated for each dataset using the MNIST-trained model.

Each figure shows:
- Moving, fixed, and registered images
- Predicted deformation magnitude and displacement arrows
- Original moving mask, fixed mask, and deformed moving mask
- Determinant-of-Jacobian (DetJac) map

Figures are saved in `mnist/visualizations/` as `mnist_example_*.png` and `quickdraw_example_*.png`.

## Files
- `dataset.py` — synthetic affine pairs for MNIST (train/val) and Quick Draw (test)
- `train.py` — model training and checkpointing
- `evaluate.py` — MSE, Dice, Hausdorff and Jacobian evaluation on both datasets
- `visualize_registration.py` — registration, deformation, mask and Jacobian visualizations
- `visualizations/` — four representative figures per dataset

## Notes
- Dice and Hausdorff use binary foreground masks (pixels > 0.5), not anatomical labels.
- MNIST results use the validation split; Quick Draw results use an unseen-domain test set.
- Results represent a 2-epoch baseline.
- The model demonstrates partial cross-domain generalization, with lower Dice and slightly worse Hausdorff distance on Quick Draw.
