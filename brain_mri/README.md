# Brain MRI Registration — TransMorph2D

## Overview
Implementation of TransMorph2D for unsupervised 2D brain MRI registration. The model learns a deformation field to align a moving MRI image with a fixed reference image.

## For TAs: Reproduce the Brain MRI Results on Rivanna

The code and the trained final model are already in our team folder on Rivanna. You do **not** need to clone anything, download data or train. Follow these steps in order. Total time is about 5 minutes once you have a GPU.

**Where everything is:**

```text
/standard/mlia/MLIA-TransMorph-2026/
├── brain_mri_final.pth              # trained final model (50 epochs, lr 1e-3, smoothness 0.1)
└── TransMorph-MLIA-Implementation/  # this repository, including the MRI data in datasets/brain_mri/
```

Both are readable by the `mlia` group.

### Step 1. Open a terminal on a GPU node

1. Go to [ood.hpc.virginia.edu](https://ood.hpc.virginia.edu) and log in.
2. Click **Interactive Apps → JupyterLab**.
3. Fill in: Partition **GPU-MIG** (or **GPU**), Hours **1**, Cores **2**, Memory **16** GB, Allocation **mlia**. Click **Launch**.
4. When the session card says **Running**, click **Connect to Jupyter**.
5. In JupyterLab, click **File → New → Terminal**.

To check that you are on a GPU, run `nvidia-smi`. It should print a table with an NVIDIA GPU.

(Alternative from a login-node shell: `ijob -A mlia -p gpu-mig --gres=gpu:1 -c 2 --mem=16G -t 01:00:00`, then continue from Step 2 when the job starts.)

### Step 2. Go to the code folder and load PyTorch

Run these one at a time:

```bash
cd /standard/mlia/MLIA-TransMorph-2026/TransMorph-MLIA-Implementation
module load apptainer/1.4.5 pytorch/2.13.0
```

The `module load` line prints "To execute the default application inside the container..." once or twice. That is normal.

### Step 3. Install the two extra packages (first time only)

The Rivanna PyTorch container does not include two packages the TransMorph code needs. Install them into your own account once:

```bash
apptainer exec $CONTAINERDIR/pytorch-2.13.0.sif pip install --user timm ml_collections pytorch-msssim
```

You only need to do this once per Rivanna account. Please don't use `pip install -r requirements.txt` here, because it pins a different PyTorch version than the container's.

### Step 4. Run the evaluation

```bash
apptainer run --nv $CONTAINERDIR/pytorch-2.13.0.sif brain_mri/evaluate.py --checkpoint /standard/mlia/MLIA-TransMorph-2026/brain_mri_final.pth --run_name final_50ep --epoch 50
```

This takes about a minute on a GPU. The license banner, the `timm` FutureWarning and the `torch.meshgrid` UserWarning at the start are harmless.

### Step 5. Check the output

The run prints one line per test pair (Pair 01 to Pair 40), then a summary that should match our report (Table 2):

```text
Number of test pairs: 40
Mean Dice before: 0.6413
Mean Dice after:  0.8130 (std 0.0211)
Mean Hausdorff before: 4.7487
Mean Hausdorff after: 4.0775 (std 0.8324)
Pairs improved (Dice): 40/40
Pairs improved (Hausdorff): 39/40
Mean DetJac: 0.9953
Mean negative Jacobian: 0.12%
```

On a CPU the run gives the same numbers (Dice may print as 0.8129 because of tiny floating-point differences) but takes 20 to 40 minutes, so a GPU is recommended. To run on a CPU anyway, leave out `--nv`.

### Troubleshooting

| What you see | Fix |
| --- | --- |
| `ModuleNotFoundError: No module named 'timm'` (or `ml_collections`) | Run Step 3, then Step 4 again. |
| `module: pytorch/2.13.0 not found` | Load both modules together, exactly as written in Step 2. |
| `WARNING: The NVIDIA Driver was not detected` | You are not on a GPU node, or `--nv` is missing. Redo Step 1, and keep `--nv` in Step 4. |
| `Permission denied` | Make sure your account is in the `mlia` group, then contact our team. |

**Note:** each evaluation run adds a row to `brain_mri/results.csv` and rewrites the files in `brain_mri/visualization_data/`. This does not change the model or the results.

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

## Visualizations

We created two scripts to visualize the MRI registration results:

- `visualize_registration.py` — Shows the registration results for one MRI test pair.
- `visualize_registration_composite.py` — Shows the results for four MRI test pairs, which we used for the final report.

Both scripts generate five types of figures:

1. **Registration results:** Original moving image, fixed image, warped image, and displacement magnitude.
2. **Displacement fields:** Predicted displacement vectors, both separately and overlaid on the fixed MRI.
3. **Deformation fields:** A regular grid transformed using the predicted displacement field, shown separately and overlaid on the moving MRI.
4. **Jacobian determinant maps:** Visualize local expansion, contraction, and possible folding.
5. **Segmentation masks:** Original moving mask, fixed ground-truth mask, and warped moving mask.

The scripts use the trained model checkpoint and load the segmentation masks and Jacobian maps saved by `evaluate.py`.

To generate the visualizations, first run evaluation using the same checkpoint:

```bash
python brain_mri/evaluate.py --checkpoint brain_mri/checkpoints/transmorph_epoch_2.pth
```

Then run:

```bash
python brain_mri/visualize_registration.py
python brain_mri/visualize_registration_composite.py
```

The current scripts display the figures using Matplotlib rather than automatically saving them.

## Files

- `dataset.py` — MRI preprocessing and dataset loading
- `train.py` — Model training and checkpointing
- `evaluate.py` — Dice, Hausdorff, and Jacobian evaluation
- `visualize_registration.py` — Registration visualizations for one test pair
- `visualize_registration_composite.py` — Composite visualizations for four test pairs
- `visualization_data/` — Saved Jacobian maps and segmentation masks from evaluation
- `checkpoints/` — Saved trained model weights
- `results.csv` — Evaluation results

## Notes
- Dataset channels are provisionally treated as moving (0) and fixed (1).
- Dice is calculated using anatomical segmentation labels 1–4.
- Results reflect a preliminary 2-epoch baseline.
