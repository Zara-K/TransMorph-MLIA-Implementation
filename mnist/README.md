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


## Running Locally

The MNIST model can be trained and evaluated locally using Python and the dependencies in `requirements.txt`.

From the repository root:

```bash
python mnist/dataset.py
python mnist/train.py
python mnist/evaluate.py
python mnist/visualize_registration.py
```

Training for 2 epochs saves the pretrained checkpoints under `mnist/checkpoints/`. Evaluation uses the 2-epoch checkpoint to measure performance on MNIST validation and unseen Quick Draw images.

## Evaluating the Pretrained Model on Rivanna

The existing 2-epoch MNIST checkpoint can be evaluated without retraining.

After completing the shared environment setup in the main README, run from the Rivanna HPC terminal:

```bash
module load miniforge
cd /standard/mlia/MLIA-TransMorph-2026/TransMorph-MLIA-Implementation
source "$HOME/.venv/bin/activate"
```

Then evaluate:

```bash
python mnist/evaluate.py
```

The evaluator uses `mnist/checkpoints/transmorph_epoch_2.pth` and evaluates 38 MNIST validation pairs and 100 Quick Draw test pairs.

No training is required if the pretrained checkpoint is already present at the expected path.

## Results
Results below are from the current checkpoint, `mnist/checkpoints/transmorph_epoch_2.pth` (2 epochs, trained on CPU).

Evaluated the MNIST-trained model on 38 MNIST validation pairs and 100 unseen Quick Draw pairs:

| Metric | MNIST Before | MNIST After | Quick Draw Before | Quick Draw After |
|--------|--------------|-------------|-------------------|------------------|
| Mean MSE | 0.054482 | 0.040270 | 0.084937 | 0.067547 |
| Mean Dice | 0.559821 | 0.660597 | 0.351361 | 0.431618 |
| Mean Hausdorff (px) | 12.389948 | 11.968919 | 13.615318 | 13.491880 |

| Transformation metric | MNIST | Quick Draw |
|-----------------------|-------|------------|
| Mean Jacobian determinant | 1.0002 | 1.0007 |
| Non-positive Jacobian | 0.03% | 0.00% |

- **MNIST:** MSE reduction of 26.1% and Dice improvement of +0.1008 (38/38 pairs improved for both).
- **Quick Draw:** MSE reduction of 20.5% and Dice improvement of +0.0803 (100/100 pairs improved for both).
- **Hausdorff:** Improvement of 0.42 px on MNIST (28/38 pairs improved), but only 0.12 px on Quick Draw (47/100 pairs improved).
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
- The model demonstrates partial cross-domain generalization, with lower Dice and almost no Hausdorff improvement on Quick Draw.
