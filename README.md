# TransMorph2D Image Registration

**Machine Learning and Image Analysis Final Project — University of Virginia**

We adapted the original authors' TransMorph2D implementation for two unsupervised image-registration tasks:

1. **Brain MRI:** Register paired MRI images and assess anatomical-mask overlap and deformation quality.
2. **MNIST → Google Quick, Draw!:** Train on MNIST digits, then evaluate the *same* model on MNIST and unseen sketch categories to examine cross-domain transfer.

We developed dataset preparation, training, evaluation, and visualization scripts around the original TransMorph2D model.

## Running Pretrained Models on Rivanna

The pretrained checkpoints and project data are stored on UVA's Rivanna cluster. **Retraining is not required** to reproduce the reported evaluation results. The workflow uses a Bash terminal, Miniforge, and a Python 3.10 virtual environment; it does not require JupyterLab or a GPU. Run substantial evaluations on an allocated compute node rather than a shared login node.

```text
/standard/mlia/MLIA-TransMorph-2026/
├── brain_mri_final.pth
└── TransMorph-MLIA-Implementation/
```

### One-Time Environment Setup

From a Rivanna Bash terminal, create a Python 3.10 virtual environment in **your own home directory** (not in the shared repository):

```bash
module load miniforge
conda create -y -p "$HOME/transmorph-python310" python=3.10 pip
conda activate "$HOME/transmorph-python310"
python -m venv "$HOME/.venv"
conda deactivate
source "$HOME/.venv/bin/activate"
cd /standard/mlia/MLIA-TransMorph-2026/TransMorph-MLIA-Implementation
python -m pip install -r requirements.txt
```

This setup is needed only once per user. The environment lives in `$HOME/.venv` because the shared project directory may not permit creating virtual-environment files. The requirements were originally generated from a local environment, so installation on Rivanna may require resolving platform-specific dependency conflicts.

### Each Subsequent Rivanna Session

```bash
module load miniforge
source "$HOME/.venv/bin/activate"
cd /standard/mlia/MLIA-TransMorph-2026/TransMorph-MLIA-Implementation
```

### Task A — Final Brain MRI Model (50 Epochs)

```bash
python brain_mri/evaluate.py \
  --checkpoint /standard/mlia/MLIA-TransMorph-2026/brain_mri_final.pth
```

Expected results over **40 test pairs**: Dice **0.8130**, Hausdorff distance **4.0775 px**, and **0.12%** negative-Jacobian pixels. The final checkpoint is intentionally outside the repository; `--checkpoint` loads it directly. See [brain_mri/README.md](brain_mri/README.md) for task details and local baseline instructions.

### Task B — MNIST and Quick Draw (2-Epoch Pretrained Model)

The evaluator expects the MNIST-trained checkpoint at `mnist/checkpoints/transmorph_epoch_2.pth`. Ensure this checkpoint is available at that path in the Rivanna repository before evaluating:

```bash
python mnist/evaluate.py
```

This evaluates **38 MNIST validation pairs** and **100 unseen Quick Draw test pairs** without retraining. See [mnist/README.md](mnist/README.md) for local training instructions and results.

## Running Locally

The original **2-epoch brain MRI baseline** and **2-epoch MNIST model** can also be trained and evaluated locally using a compatible Python environment and the project datasets. Local training is optional and is **not** needed to evaluate the pretrained Rivanna checkpoints.

From the repository root, after setting up a local environment:

```bash
python brain_mri/dataset.py
python brain_mri/test_model.py
python brain_mri/train.py --run_name baseline --epochs 2 --lr 1e-4 --smooth 0.1 --loss mse
```

For MNIST training and evaluation:

```bash
python mnist/dataset.py
python mnist/train.py
python mnist/evaluate.py
python mnist/visualize_registration.py
```

The MRI visualization scripts currently load the **local 2-epoch baseline**, not the final 50-epoch checkpoint. Consult the task-specific READMEs for checkpoint paths and figure generation.

## Repository Structure

```text
TransMorph-MLIA-Implementation/
├── TransMorph code/RaFD/TransMorph2D/   # Original model implementation
├── brain_mri/
│   ├── dataset.py
│   ├── inspect_dataset.py
│   ├── test_model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── visualize_registration.py
│   ├── visualize_registration_composite.py
│   ├── run_experiments.sh
│   └── README.md
├── mnist/
│   ├── dataset.py
│   ├── train.py
│   ├── evaluate.py
│   ├── visualize_registration.py
│   └── README.md
├── datasets/
│   ├── brain_mri/
│   ├── mnist/
│   └── google_quickdraw/
├── requirements.txt
└── README.md
```

Large datasets and pretrained checkpoints may be absent from the GitHub checkout. The required project files are maintained on Rivanna. Run commands from the **repository root**.

## Environment and Model

The project was developed using Python 3.10. Local baseline experiments used Apple Silicon MPS for MRI and CPU for MNIST; the larger MRI training experiments ran on UVA Rivanna. Pretrained evaluation on Rivanna can use the Python 3.10 `.venv` described above, without retraining.

TransMorph2D takes a moving and fixed grayscale image together as input (`B × 2 × 128 × 128`), predicts a two-channel displacement field, and warps the moving image toward the fixed image. Its Swin Transformer-based encoder learns registration **without ground-truth deformation fields**. Our baseline objective was:

```text
Loss = MSE(warped moving image, fixed image) + 0.1 × gradient smoothness loss
```

Segmentation masks are warped with nearest-neighbor interpolation to preserve discrete labels.

## Task A — Brain MRI Registration

### Data and Training

- **1,657** MRI training/validation pairs, split **1,491/166** (90/10).
- **40** held-out registration test pairs with anatomical masks (labels 1–4; 0 is background).
- Original image size **100 × 76**, zero-padded to **128 × 128** and cropped for evaluation.
- Channel 0 is treated as moving; channel 1 as fixed.
- **Initial local baseline:** 2 epochs, Adam, learning rate `1e-4`, batch size 4, MSE + `0.1` smoothness, Apple Silicon MPS.
- **Final Rivanna model:** 50 epochs, learning rate `1e-3`, MSE + `0.1` smoothness; checkpoint `brain_mri_final.pth`.

### MRI Results

| Metric | Before registration | 2-epoch local baseline | 50-epoch final model |
|---|---:|---:|---:|
| Mean Dice | 0.6413 | 0.7779 | **0.8130** |
| Mean Hausdorff distance (px) | 4.7487 | 4.2706 | **4.0775** |
| Mean Jacobian determinant | — | 0.9999 | 0.9953 |
| Negative-Jacobian pixels | — | 0.10% | 0.12% |
| Pairs improved in Dice | — | 40/40 | 40/40 |
| Pairs improved in Hausdorff | — | 35/40 | 39/40 |

The final model's Dice standard deviation was **0.0211**, and Hausdorff standard deviation was **0.8324 px**. The two-epoch baseline and 50-epoch final model are **different checkpoints**.

### MRI Experiments

`brain_mri/run_experiments.sh` supports Rivanna experiments varying loss (MSE, NCC, SSIM), learning rate, smoothness weight, and epoch count. Key outcomes:

- Longer training improved registration Dice; the final 50-epoch run performed best among the recorded configurations.
- Reducing smoothness increased deformation folding; excessive smoothness reduced registration accuracy.
- NCC improved Dice in one comparison but produced substantially more folding.
- The original SSIM loss assumed 0–255 intensities while these images used 0–1 intensities, limiting that experiment's interpretability.

See `brain_mri/results.csv` and the final report for the full experiment table and analysis. **Final hyperparameters were selected using test-set results**, so the final reported performance may be optimistic.

### MRI Visualizations

```bash
python brain_mri/visualize_registration.py
python brain_mri/visualize_registration_composite.py
```

These scripts show registration examples, displacement/deformation fields, Jacobian maps, and warped masks. **They currently load the original two-epoch MRI checkpoint directly**, so they do not automatically visualize the final 50-epoch model. To visualize another checkpoint, update the scripts' checkpoint path and rerun evaluation with the same weights first. Evaluation also writes visualization data and appends results to `brain_mri/results.csv`.

## Task B — MNIST to Google Quick, Draw!

### Data and Method

- **187** MNIST digit images: **149** for training and **38** for validation.
- **100** unseen Google Quick Draw sketches from five categories: circle, envelope, moon, T-shirt, and triangle.
- Images resized to **128 × 128**; moving/fixed pairs generated with reproducible rotations (up to ±15°) and translations (up to ±10 pixels).
- Foreground masks for Dice and Hausdorff evaluation are derived by thresholding image intensity at **0.5**, not from independently annotated segmentations.
- Trained on MNIST for **2 epochs** with Adam, learning rate `1e-4`, batch size 4, MSE + `0.1` smoothness.
- **No training on Quick Draw**: the same MNIST-trained model is evaluated on both datasets.

### Task B Results

Results using the 2-epoch MNIST checkpoint (`mnist/checkpoints/transmorph_epoch_2.pth`):

| Metric | MNIST validation (38 pairs) | Quick Draw (100 pairs) |
|---|---:|---:|
| MSE before → after | 0.054482 → 0.040270 | 0.084937 → 0.067547 |
| Dice before → after | 0.559821 → **0.660597** | 0.351361 → **0.431618** |
| Hausdorff (px) before → after | 12.389948 → 11.968919 | 13.615318 → 13.491880 |
| Mean Jacobian determinant | 1.0002 | 1.0007 |
| Non-positive-Jacobian pixels | 0.03% | 0.00% |

MSE and Dice improved on all 38 MNIST pairs and all 100 Quick Draw pairs. Hausdorff distance improved on 28/38 MNIST pairs and 47/100 Quick Draw pairs. The results indicate partial transfer to unseen image content, although Quick Draw registration remains less accurate overall. Because both datasets use similar synthetic transformations, this primarily tests transfer across image content.

To generate Task B figures, after ensuring the pretrained checkpoint is accessible:

```bash
python mnist/visualize_registration.py
```

This saves four MNIST and four Quick Draw examples to `mnist/visualizations/`.

## Evaluation Metrics

- **MSE:** Pixelwise image similarity; lower is better.
- **Dice (DSC):** Overlap of warped and fixed masks; higher is better.
- **Hausdorff distance (HD):** Maximum bidirectional nearest-point distance between compared regions; lower is better.
- **Jacobian determinant:** Local area change under the deformation.
- **Negative-Jacobian percentage:** Proportion of pixels showing local orientation reversal/folding; lower is better.

MRI uses course-provided anatomical labels, whereas MNIST/Quick Draw uses thresholded foreground masks. Scores across the two tasks are therefore not directly equivalent.

## Reproducibility Notes

- Use the pretrained checkpoints on Rivanna; do not retrain to reproduce reported evaluations.
- The MRI evaluator appends to `brain_mri/results.csv` and updates files in `brain_mri/visualization_data/`.
- MRI visualization scripts currently target the older two-epoch baseline.

## Reference

Chen, J., Frey, E. C., He, Y., Segars, W. P., Li, Y., & Du, Y. (2022). *TransMorph: Transformer for unsupervised medical image registration*. **Medical Image Analysis, 82**, 102615. https://arxiv.org/abs/2111.10480

We used the authors' TransMorph2D model as a starting point and implemented the project-specific data handling, training, evaluation, and visualization workflows.
