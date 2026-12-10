# TransMorph2D Image Registration

**Machine Learning and Image Analysis Final Project — University of Virginia**

For this project, we used TransMorph2D to register images and see how well the model works on different types of data. We completed two parts:

1. **Brain MRI registration:** Train TransMorph on brain MRI pairs and evaluate how well the registered images and segmentation masks line up.
2. **MNIST to Google Quick, Draw!:** Train TransMorph on MNIST digits and test the same model on sketches it has not seen before.

We used the original authors' TransMorph2D model code and wrote our own scripts for loading the course datasets, training, evaluation, and visualizations.

## For TAs: Running Our Code on Rivanna
 
To reproduce our brain MRI results on Rivanna, follow the step-by-step instructions in **[brain_mri/README.md](brain_mri/README.md#for-tas-reproduce-the-brain-mri-results-on-rivanna)**. The code and the trained final model are already in our team folder at `/standard/mlia/MLIA-TransMorph-2026/`, so you don't need to clone, download data or train anything.
 

## Repository Structure

```text
TransMorph-MLIA-Implementation/
├── TransMorph code/RaFD/TransMorph2D/  # Original TransMorph2D model
├── brain_mri/
│   ├── dataset.py                      # Load and pad MRI image pairs
│   ├── inspect_dataset.py              # Look at example MRI images/masks
│   ├── test_model.py                   # Test that the model runs
│   ├── train.py                        # Train MRI model
│   ├── evaluate.py                     # MRI Dice, Hausdorff, Jacobian metrics
│   ├── visualize_registration.py       # Visualize one MRI pair
│   ├── visualize_registration_composite.py  # Visualize four MRI pairs
│   ├── run_experiments.sh              # MRI experiments on Rivanna
│   ├── results.csv                     # Saved experiment results
│   └── README.md
├── mnist/
│   ├── dataset.py                      # MNIST and Quick Draw data loading
│   ├── train.py                        # Train on MNIST
│   ├── evaluate.py                     # Test on MNIST and Quick Draw
│   ├── visualize_registration.py       # Save registration figures
│   └── README.md
├── datasets/
│   ├── brain_mri/
│   ├── mnist/
│   └── google_quickdraw/
└── README.md
```

The `checkpoints/`, `visualization_data/`, and `visualizations/` folders contain saved outputs from training and evaluation. Some datasets and checkpoints may need to be downloaded or copied separately because of their file sizes.

## Setup

We used Python 3.10, PyTorch, NumPy, Matplotlib, SciPy, and the packages needed by the original TransMorph code. The project was run locally on a Mac and on UVA's Rivanna cluster for the larger MRI experiments.

From the main repository folder, create and activate a virtual environment:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision numpy scipy matplotlib pillow einops timm
```

This is a basic package list, not a version-locked environment. You may need to install additional dependencies required by the original model code.

**Run the commands below from the main repository folder**, not from inside `brain_mri/` or `mnist/`.

## How the Model Works

TransMorph takes two images: a **moving** image that needs to be aligned and a **fixed** reference image. It predicts a displacement field and uses that field to warp the moving image toward the fixed image.

We used the 2D version of TransMorph with a Swin Transformer encoder. The model takes two grayscale images together as an input of shape `(B, 2, 128, 128)` and outputs the warped image and a two-channel displacement field.

The model is trained without ground-truth deformation fields. Instead, it learns by trying to make the warped image similar to the fixed image while keeping the predicted deformation reasonably smooth.

Our baseline loss was:

```text
Loss = MSE(warped image, fixed image) + 0.1 * gradient smoothness loss
```

We used nearest-neighbor interpolation when warping segmentation masks so that the segmentation labels do not become fractional values.

## Task (a): Brain MRI Registration

### Dataset

The MRI data were provided for the course:

| File | Contents |
| --- | --- |
| `brain_train_image_final.npy` | 1,657 image pairs for training/validation |
| `brain_test_image_for_registration.npy` | 40 test image pairs |
| `brain_test_label_for_registration.npy` | Segmentation masks for the 40 test pairs |

The original images are `100 × 76` pixels. We padded them to `128 × 128` to work with TransMorph2D and cropped the outputs back to the original size for evaluation. Channel 0 is treated as moving and channel 1 as fixed.

We split the training data 90/10 into 1,491 training pairs and 166 validation pairs. The segmentation masks use labels 1–4, with 0 for the background.

### Training

To check the dataset and model:

```bash
python brain_mri/dataset.py
python brain_mri/test_model.py
```

To train the two-epoch baseline using the updated training script:

```bash
python brain_mri/train.py --run_name baseline --epochs 2 --lr 1e-4 --smooth 0.1 --loss mse
```

The updated script saves models in `brain_mri/checkpoints/<run_name>/`. Earlier checkpoints were saved directly in `brain_mri/checkpoints/`, so both folder layouts may appear in the project.

### Evaluation

To evaluate a model trained with the updated script:

```bash
python brain_mri/evaluate.py --run_name baseline --epoch 2
```

To evaluate our original local two-epoch checkpoint:

```bash
python brain_mri/evaluate.py --checkpoint brain_mri/checkpoints/transmorph_epoch_2.pth
```

We measured Dice score and Hausdorff distance using the provided segmentation masks, along with the Jacobian determinant and percentage of pixels with negative Jacobian values. The evaluation also saves data for the figures in `brain_mri/visualization_data/` and adds a row to `brain_mri/results.csv`.

### Results

Our original local two-epoch model gave these results on the 40 MRI test pairs:

| Metric | Before | After |
| --- | ---: | ---: |
| Mean Dice | 0.6413 | 0.7779 |
| Mean Hausdorff (pixels) | 4.7487 | 4.2706 |

- Dice improved for all 40 pairs.
- Hausdorff distance improved for 35 of 40 pairs.
- Mean Jacobian determinant: **0.9999**.
- Negative Jacobian pixels: **0.10%**.

We also ran additional experiments on Rivanna with different losses, learning rates, smoothness weights, and numbers of epochs. A separate final 50-epoch MRI run, using MSE, learning rate `1e-3`, and smoothness weight `0.1`, achieved a mean Dice of **0.813** and Hausdorff distance of **4.08 pixels**, with **0.12%** negative Jacobian pixels. These are results from a different checkpoint than the local two-epoch model.

### MRI Visualizations

After running evaluation, use:

```bash
python brain_mri/visualize_registration.py
python brain_mri/visualize_registration_composite.py
```

The first script shows one example. The composite script shows four MRI pairs, including moving/fixed/warped images, deformation fields, Jacobian maps, and original/fixed/warped segmentation masks.

**Note:** The current visualization scripts load `brain_mri/checkpoints/transmorph_epoch_2.pth` directly. If you want figures from another experiment, update that checkpoint path and rerun evaluation with the same checkpoint first. The scripts display the figures, so save them separately if needed for the report.

### Extra MRI Experiments

`brain_mri/run_experiments.sh` runs the experiments on Rivanna. We tested MSE, NCC, and SSIM losses; 2, 5, and 10 epochs; different learning rates; and smoothness weights from 0 to 1.

This shell script uses Rivanna-specific paths and an Apptainer container, so it is **not meant to run directly on a Mac**. Individual experiments can still be run locally by changing the arguments to `brain_mri/train.py`.

### Rivanna Experiments and Final Model (Sofia Cordovez)
 
Sofia ran the MRI experiments and trained the final model on UVA's Rivanna cluster. This included:
 
- Setting up training on a Rivanna GPU node (the PyTorch container plus the extra packages TransMorph needs)
- Updating `train.py` so the loss, learning rate, smoothness weight, number of epochs and run name can be set from the command line, with each run saved to its own checkpoint folder and the training time printed
- Updating `evaluate.py` to load a specific run or checkpoint, report mean ± standard deviation, and add a row to `results.csv` for every evaluation
- Writing `run_experiments.sh` to train and evaluate all of the experiments in one go
- Training the final 50-epoch model and saving it to the team folder on Rivanna

#### Running on Rivanna

In a JupyterLab or shell session on a GPU node:

```bash
module load apptainer/1.4.5 pytorch/2.13.0
alias py="apptainer run --nv $CONTAINERDIR/pytorch-2.13.0.sif"

# one-time install of extra packages
apptainer exec --nv $CONTAINERDIR/pytorch-2.13.0.sif pip install --user timm ml_collections pytorch-msssim

py brain_mri/train.py --epochs 50 --lr 1e-3 --smooth 0.1 --loss mse --run_name final_50ep
py brain_mri/evaluate.py --run_name final_50ep --epoch 50
```

The `rm: cannot remove '/usr/local/cuda/compat/lib'` messages printed by the container are harmless. On a slice of an NVIDIA RTX PRO 6000 GPU, one epoch takes about 8 seconds, so the final model trains in about 7 minutes.

The final model is saved at `/standard/mlia/MLIA-TransMorph-2026/brain_mri_final.pth` on Rivanna (readable by the `mlia` group). To evaluate it directly:

```bash
py brain_mri/evaluate.py --checkpoint /standard/mlia/MLIA-TransMorph-2026/brain_mri_final.pth --run_name final_50ep --epoch 50
```

#### Experiment Results

Each experiment changes one setting from the baseline (MSE, 2 epochs, learning rate `1e-4`, smoothness `0.1`) and is evaluated on the 40 MRI test pairs. Before registration, Dice is 0.641 and Hausdorff distance is 4.75 pixels. Full numbers are in `brain_mri/results.csv`.

| Parameter | Setting | Dice | Hausdorff (px) | Negative Jacobian (%) |
| --- | --- | ---: | ---: | ---: |
| Baseline | Standard | 0.772 | 4.34 | 0.07 |
| Loss | NCC | 0.788 | 4.38 | 3.51 |
| Loss | SSIM* | 0.718 | 4.49 | 0.00 |
| Epochs | 5 | 0.787 | 4.25 | 0.09 |
| Epochs | 10 | 0.795 | 4.26 | 0.11 |
| Learning rate | 1e-3 | 0.795 | 4.23 | 0.10 |
| Learning rate | 1e-5 | 0.702 | 4.60 | 0.00 |
| Learning rate | 1e-6 | 0.641 | 4.75 | 0.00 |
| Smoothness | 0 | 0.788 | 4.35 | 4.68 |
| Smoothness | 0.01 | 0.788 | 4.26 | 2.94 |
| Smoothness | 1 | 0.722 | 4.49 | 0.00 |
| **Final model** | 50 epochs, lr 1e-3 | **0.813 ± 0.021** | **4.08 ± 0.83** | **0.12** |

What we found:

- **Smoothness weight** shows a clear trade-off between accuracy and smoothness. With no smoothing, 4.68% of pixels fold; with `0.1`, only 0.07% fold; with `1`, nothing folds but Dice drops to 0.722.
- **NCC** reaches a higher Dice score than MSE but folds more (3.51%).
- **Training longer** keeps improving Dice without increasing folding.
- **Learning rate** `1e-3` learns fastest, while `1e-6` does not learn at all in 2 epochs (the deformation stays the identity).
- The **final model** uses the fastest learning rate and 50 epochs, but keeps MSE and smoothness `0.1` because they give the best balance between accuracy and smoothness. It improved Dice on all 40 pairs and Hausdorff distance on 39 of 40.

*The SSIM loss in the original code assumes pixel values from 0 to 255, while our images are from 0 to 1, so it gives almost no training signal. This result reflects that mismatch rather than SSIM itself.

Results can vary by about ±0.01 Dice between runs because of random weight initialization. The final settings were chosen using test-set results, so its numbers may be slightly optimistic.

## Task (b): MNIST to Google Quick, Draw!

### Dataset

For the second task, we trained TransMorph on **187 MNIST digit images**, using 149 for training and 38 for validation. The images were organized by digit class (0–9).

We then tested the trained model on **100 Google Quick, Draw! images** from five categories: circle, envelope, moon, T-shirt, and triangle. None of the Quick Draw images were used for training.

All images were resized to `128 × 128`. We made moving/fixed pairs by applying random but reproducible rotations (up to ±15°) and translations (up to ±10 pixels) to the images. This lets us evaluate registration even though the datasets do not come with paired images.

For Dice and Hausdorff calculations, we created binary foreground masks by thresholding pixel intensities at `0.5`. Unlike the MRI masks, these are not independently labeled ground-truth segmentations.

### Training and Evaluation

Run these commands from the repository root:

```bash
python mnist/dataset.py
python mnist/train.py
python mnist/evaluate.py
python mnist/visualize_registration.py
```

We trained for two epochs with Adam, learning rate `1e-4`, batch size 4, and MSE plus `0.1` times the gradient smoothness loss. The trained model is saved in `mnist/checkpoints/`.

The same MNIST-trained model is evaluated on both the MNIST validation pairs and the unseen Quick Draw images. We did **not** train a separate model on Quick Draw.

### Results

Results from the current two-epoch checkpoint (`mnist/checkpoints/transmorph_epoch_2.pth`):

| Metric | MNIST validation (38 pairs) | Quick Draw (100 pairs) |
| --- | ---: | ---: |
| MSE before | 0.054482 | 0.084937 |
| MSE after | 0.040270 | 0.067547 |
| Dice before | 0.559821 | 0.351361 |
| Dice after | 0.660597 | 0.431618 |
| Hausdorff before (px) | 12.389948 | 13.615318 |
| Hausdorff after (px) | 11.968919 | 13.491880 |
| Mean Jacobian determinant | 1.0002 | 1.0007 |
| Non-positive Jacobian pixels | 0.03% | 0.00% |

Registration improved MSE and Dice on **all 38 MNIST pairs** and **all 100 Quick Draw pairs**. Mean Hausdorff distance also went down on both datasets, but less consistently: it improved for 28 of 38 MNIST pairs and only 47 of 100 Quick Draw pairs. Quick Draw scores were lower overall, and its Hausdorff gain was very small (0.12 px).

This suggests that the model learned registration behavior that transfers somewhat to new kinds of images, but it does not work equally well on every domain or every metric. Both datasets use similar synthetic transformations, so the main difference in this experiment is the image content.

### Visualizations

Running `python mnist/visualize_registration.py` saves four MNIST examples and four Quick Draw examples in `mnist/visualizations/`.

Each figure includes moving, fixed, and registered images; the predicted deformation; original and warped masks; and a Jacobian determinant map.

## Evaluation Metrics

We used the following metrics for both tasks:

| Metric | What it tells us |
| --- | --- |
| **MSE** | How similar the registered image is to the fixed image (lower is better) |
| **Dice score (DSC)** | How much the segmentation masks overlap (higher is better) |
| **Hausdorff distance (HD)** | How far apart the compared foreground regions are at their worst-matching points (lower is better) |
| **Jacobian determinant (DetJac)** | How the predicted deformation changes local area |
| **Negative Jacobian percentage** | How often the deformation folds or reverses local orientation (lower is better) |

The MRI evaluation uses provided anatomical labels, while the MNIST/Quick Draw evaluation uses thresholded foreground masks. Because the masks and datasets are different, the absolute scores should not be compared as if they measure identical tasks.

## Notes

- Make sure the datasets are in the `datasets/` folder before running anything.
- Run commands from the repository root so the file paths work correctly.
- The MRI evaluation script appends to `results.csv` each time it runs.
- Run MRI evaluation before generating the mask and Jacobian figures, since the visualization scripts load files created by `evaluate.py`.
- Use the same checkpoint for evaluation and visualization. Our older local MRI checkpoint and the newer Rivanna models are separate runs.
- Checkpoint files are large and may not be included in GitHub. You may need to get them from the team separately.
- Some results in earlier versions of our report came from different runs. When comparing numbers, make sure they are from the same checkpoint and evaluation code.

## Reference

Chen, J., Frey, E. C., He, Y., Segars, W. P., Li, Y., & Du, Y. (2022). *TransMorph: Transformer for unsupervised medical image registration*. Medical Image Analysis, 82, 102615. https://arxiv.org/abs/2111.10480

We used the authors' TransMorph2D implementation as the starting point and added our own dataset processing, training, evaluation, and visualization scripts for the course project.
