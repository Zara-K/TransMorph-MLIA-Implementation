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

### Final brain MRI model (50 epochs)

Follow the detailed GPU-session, container, dependency, and troubleshooting instructions in **[brain_mri/README.md](brain_mri/README.md)**. In a Rivanna GPU session, from the repository root (TransMorph-MLIA-Implementation):

```bash
module load apptainer/1.4.5 pytorch/2.13.0
# First time in your account, if these packages are missing:
apptainer exec $CONTAINERDIR/pytorch-2.13.0.sif \
  pip install --user timm ml_collections pytorch-msssim

apptainer run --nv $CONTAINERDIR/pytorch-2.13.0.sif \
  brain_mri/evaluate.py \
  --checkpoint /standard/mlia/MLIA-TransMorph-2026/brain_mri_final.pth \
  --run_name final_50ep --epoch 50
```

Expected results over **40 test pairs**: Dice **0.8130**, Hausdorff distance **4.0775 px**, and **0.12%** negative-Jacobian pixels. The checkpoint is outside the source-code folder intentionally; `--checkpoint` loads it directly.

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

## Baseline Evaluation and Visualizations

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
