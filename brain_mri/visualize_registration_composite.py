import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "TransMorph code" / "RaFD" / "TransMorph2D"

sys.path.insert(0, str(MODEL_DIR))

from models.TransMorph import TransMorph
from models.configs_TransMorph import get_2DTransMorph_config

# Use CPU for compatibility.
device = torch.device("cpu")

# Load all four test pairs
data_path = (
    PROJECT_ROOT
    / "datasets"
    / "brain_mri"
    / "brain_test_image_for_registration.npy"
)

images = np.load(data_path)

padding = (26, 26, 14, 14)
num_pairs = min(4, len(images))

# Collect all visualization results
results = []

for pair_index in range(num_pairs):

    moving_original = images[pair_index, 0]
    fixed_original = images[pair_index, 1]

    # Load previously saved Jacobian and segmentation results
    visualization_path = (
        PROJECT_ROOT
        / "brain_mri"
        / "visualization_data"
        / f"registration_{pair_index:02d}.npz"
    )

    saved_data = np.load(visualization_path)

    jacobian = saved_data["jacobian"]
    moving_mask = saved_data["moving_mask"]
    fixed_mask = saved_data["fixed_mask"]
    warped_mask = saved_data["warped_mask"]

    # Prepare MRI images
    moving = torch.from_numpy(moving_original).float()[None, None]
    fixed = torch.from_numpy(fixed_original).float()[None, None]

    moving = F.pad(moving, padding).to(device)
    fixed = F.pad(fixed, padding).to(device)

    # Initialize TransMorph2D (random weights).
    config = get_2DTransMorph_config()
    config.img_size = (128, 128)

    model = TransMorph(config).to(device)

    checkpoint_path = (
        PROJECT_ROOT
        / "brain_mri"
        / "checkpoints"
        / "transmorph_epoch_2.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Loaded trained checkpoint:", checkpoint_path.name)

    # Run model to obtain warped MRI and deformation field
    with torch.no_grad():
        warped, flow = model(torch.cat([moving, fixed], dim=1))

    warped_image = warped[0, 0, 14:114, 26:102].cpu().numpy()
    flow_np = flow[0, :, 14:114, 26:102].cpu().numpy()

    flow_magnitude = np.sqrt(flow_np[0]**2 + flow_np[1]**2)

    results.append({
        "moving": moving_original,
        "fixed": fixed_original,
        "warped": warped_image,
        "flow": flow_np,
        "magnitude": flow_magnitude,
        "jacobian": jacobian,
        "moving_mask": moving_mask,
        "fixed_mask": fixed_mask,
        "warped_mask": warped_mask
    })


# ==========================================
# FIGURE 1: MRI REGISTRATION RESULTS
# ==========================================

fig, axes = plt.subplots(
    num_pairs, 4,
    figsize=(14, 12),
    squeeze=False
    #layout="constrained"
)

for i, r in enumerate(results):
    axes[i, 0].imshow(r["moving"], cmap="gray", vmin=0, vmax=1)
    axes[i, 0].set_title(f"Pair {i+1}: Moving", fontsize=11, pad=8)

    axes[i, 1].imshow(r["fixed"], cmap="gray", vmin=0, vmax=1)
    axes[i, 1].set_title(f"Pair {i+1}: Fixed", fontsize=11, pad=8)

    axes[i, 2].imshow(r["warped"], cmap="gray", vmin=0, vmax=1)
    axes[i, 2].set_title(f"Pair {i+1}: Warped", fontsize=11, pad=8)

    im = axes[i, 3].imshow(r["magnitude"], cmap="magma")
    axes[i, 3].set_title(
        f"Pair {i+1}: Deformation Magnitude",
        fontsize=11, pad=8
    )

for ax in axes.flat:
    ax.axis("off")

fig.suptitle("MRI Registration Results", fontsize=16, fontweight="bold")

fig.subplots_adjust(right=0.82, top=0.92, hspace=0.35, wspace=0.25)

# Add colorbar in a manually positioned axis
cbar_ax = fig.add_axes([0.91, 0.15, 0.02, 0.7])

fig.colorbar(
    im,
    cax=cbar_ax,
    label="Displacement Magnitude"
)

plt.show()



# ==========================================
# FIGURE 2: DEFORMATION FIELDS
# ==========================================

fig, axes = plt.subplots(
    num_pairs, 2,
    figsize=(12, 16),
    squeeze=False,
    layout="constrained"
)

for i, r in enumerate(results):
    flow = r["flow"]
    height, width = flow.shape[1:]

    y, x = np.mgrid[0:height, 0:width]

    # Standalone deformation field
    axes[i, 0].quiver(
        x, y,
        flow[1],
        -flow[0],
        color="red",
        angles="xy",
        scale_units="xy",
        scale=1,
        width=0.0015
    )

    axes[i, 0].set_title(
        f"Pair {i+1}: Deformation Field",
        fontsize=11,
        pad=10
    )
    axes[i, 0].set_xlim(0, width)
    axes[i, 0].set_ylim(height, 0)
    axes[i, 0].set_aspect("equal")
    axes[i, 0].axis("off")

    # Deformation field overlaid on fixed MRI
    axes[i, 1].imshow(
        r["fixed"],
        cmap="gray",
        origin="upper"
    )

    axes[i, 1].quiver(
        x, y,
        flow[1],
        -flow[0],
        color="red",
        angles="xy",
        scale_units="xy",
        scale=1,
        width=0.0015
    )

    axes[i, 1].set_title(
        f"Pair {i+1}: Field Overlaid on Fixed MRI",
        fontsize=11,
        pad=10
    )
    axes[i, 1].set_xlim(0, width)
    axes[i, 1].set_ylim(height, 0)
    axes[i, 1].set_aspect("equal")
    axes[i, 1].axis("off")

fig.suptitle(
    "Predicted Deformation Fields",
    fontsize=16,
    fontweight="bold"
)

plt.show()



# ==========================================
# FIGURE 3: JACOBIAN DETERMINANTS
# ==========================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(11, 10),
    layout="constrained"
)

vmin = min(r["jacobian"].min() for r in results)
vmax = max(r["jacobian"].max() for r in results)

for i, r in enumerate(results):
    im = axes.flat[i].imshow(
        r["jacobian"],
        cmap="coolwarm",
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest"
    )

    axes.flat[i].set_title(
        f"Pair {i+1}",
        fontsize=12,
        pad=8
    )
    axes.flat[i].axis("off")

fig.suptitle(
    "Determinant-of-Jacobian Maps",
    fontsize=16,
    fontweight="bold"
)

fig.colorbar(
    im,
    ax=axes.ravel().tolist(),
    shrink=0.85,
    pad=0.04,
    label="Determinant of Jacobian"
)

plt.show()


# ==========================================
# FIGURE 4: SEGMENTATION MASKS
# ==========================================

fig, axes = plt.subplots(
    num_pairs, 3,
    figsize=(13, 14),
    squeeze=False,
    layout="constrained"
)

for i, r in enumerate(results):
    axes[i, 0].imshow(
        r["moving_mask"],
        cmap="tab10",
        vmin=0,
        vmax=4,
        interpolation="nearest"
    )
    axes[i, 0].set_title(
        f"Pair {i+1}: Moving Mask",
        fontsize=11,
        pad=8
    )

    axes[i, 1].imshow(
        r["fixed_mask"],
        cmap="tab10",
        vmin=0,
        vmax=4,
        interpolation="nearest"
    )
    axes[i, 1].set_title(
        f"Pair {i+1}: Fixed Ground Truth",
        fontsize=11,
        pad=8
    )

    axes[i, 2].imshow(
        r["warped_mask"],
        cmap="tab10",
        vmin=0,
        vmax=4,
        interpolation="nearest"
    )
    axes[i, 2].set_title(
        f"Pair {i+1}: Warped Moving Mask",
        fontsize=11,
        pad=8
    )

for ax in axes.flat:
    ax.axis("off")

fig.suptitle(
    "Segmentation Mask Registration Results",
    fontsize=16,
    fontweight="bold"
)

plt.show()