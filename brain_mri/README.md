# Brain MRI Registration — TransMorph2D

## Overview

Unsupervised 2D brain MRI registration using TransMorph2D (Swin Transformer encoder). The model predicts a dense displacement field to align a moving MRI with a fixed MRI. **The final 50-epoch model is pretrained; no retraining is needed for evaluation.**

## For TAs: Reproduce Final Results on Rivanna

The source code, test data, and final checkpoint are stored together in our team directory (the checkpoint is outside the repository):

```text
/standard/mlia/MLIA-TransMorph-2026/
├── brain_mri_final.pth
└── TransMorph-MLIA-Implementation/
    ├── brain_mri/evaluate.py
    └── datasets/brain_mri/
```

## Evaluating the Pretrained 50-Epoch Model on Rivanna

The final brain MRI model was trained for 50 epochs on UVA Rivanna. Its pretrained checkpoint is stored at:

```text
/standard/mlia/MLIA-TransMorph-2026/brain_mri_final.pth
```

After completing the shared environment setup in the main README, activate the virtual environment from the Rivanna HPC terminal:

```bash
module load miniforge
cd /standard/mlia/MLIA-TransMorph-2026/TransMorph-MLIA-Implementation
source "$HOME/.venv/bin/activate"
```

Run evaluation:

```bash
python brain_mri/evaluate.py \
  --checkpoint /standard/mlia/MLIA-TransMorph-2026/brain_mri_final.pth
```

The script loads the pretrained weights and evaluates 40 held-out MRI test pairs without retraining.

Expected results:
- Mean Dice: **0.8130**
- Mean Hausdorff distance: **4.0775 px**
- Negative-Jacobian pixels: **0.12%**

## Dataset and Method

- Course-provided data: 1,657 MRI pairs split 90/10 (1,491 train; 166 validation), plus 40 held-out test pairs and anatomical segmentation masks.
- Original images: `100 × 76`; zero-padded to `128 × 128` for the model and cropped back for evaluation.
- Channel 0 is treated as moving; channel 1 as fixed. Dice is computed on anatomical labels 1–4, excluding background.
- Training objective: MSE image similarity + `0.1 ×` gradient smoothness regularization; optimizer: Adam.
- Metrics: Dice similarity, bidirectional Hausdorff distance (pixels), mean Jacobian determinant, and percentage of negative Jacobian pixels.

## Training Runs and Results

| | Initial local baseline | Final Rivanna model |
|---|---:|---:|
| Epochs | 2 | 50 |
| Learning rate | `1e-4` | `1e-3` |
| Hardware | Apple Silicon MPS | UVA Rivanna |
| Mean Dice before → after | 0.6413 → 0.7779 | 0.6413 → **0.8130** |
| Mean Hausdorff before → after (px) | 4.7487 → 4.2706 | 4.7487 → **4.0775** |
| Pairs improved (Dice / Hausdorff) | 40/40 · 35/40 | 40/40 · 39/40 |
| Mean Jacobian determinant | 0.9999 | 0.9953 |
| Negative Jacobian pixels | ~0.10% | 0.12% |

The initial local baseline used batch size 4. The final model was trained with MSE similarity loss and smoothness weight 0.1. Other Rivanna experiments explored loss functions, learning rates, smoothness weights, and training durations; see the project report for details.

## Local 2-Epoch Baseline Evaluation and Visualizations

The two visualization scripts currently reference the **2-epoch baseline checkpoint**, not `brain_mri_final.pth`. To reproduce baseline figures, ensure `brain_mri/checkpoints/transmorph_epoch_2.pth` exists at the path expected by those scripts, then run from the repository root:

```bash
python brain_mri/evaluate.py --checkpoint brain_mri/checkpoints/transmorph_epoch_2.pth
python brain_mri/visualize_registration.py
python brain_mri/visualize_registration_composite.py
```

These scripts display single-pair and four-pair registration images, displacement/deformation fields, Jacobian maps, and segmentation masks. **Do not label these baseline visualizations as final-model outputs.** To visualize the final model, the visualization scripts' checkpoint paths must first be updated to use the 50-epoch weights.

## Files

- `dataset.py` — data loading and preprocessing
- `train.py` — training and checkpoint saving
- `evaluate.py` — pretrained evaluation and metrics
- `visualize_registration.py` / `visualize_registration_composite.py` — registration figures
- `run_experiments.sh` — Rivanna experiment automation
- `results.csv` — evaluation summaries (new runs append rows)
- `visualization_data/` — per-pair evaluation outputs

For Task B (MNIST → Google Quick, Draw!), see `mnist/README.md`.
