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

# Load one registration pair.
data_path = (
    PROJECT_ROOT
    / "datasets"
    / "brain_mri"
    / "brain_test_image_for_registration.npy"
)

images = np.load(data_path)

pair_index = 0

moving_original = images[pair_index, 0]
fixed_original = images[pair_index, 1]

# Load saved Jacobian map and segmentation masks from evaluate.py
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

# Convert to PyTorch tensors.
moving = torch.from_numpy(moving_original).float()[None, None]
fixed = torch.from_numpy(fixed_original).float()[None, None]

# Pad to 128 x 128.
padding = (26, 26, 14, 14)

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

# Run registration.
with torch.no_grad():
    warped, flow = model(torch.cat([moving, fixed], dim=1))

# Remove padding for visualization.
warped_image = warped[0, 0, 14:114, 26:102].cpu().numpy()
flow_np = flow[0, :, 14:114, 26:102].cpu().numpy()

# Figure 1: MRI Registration Results
fig, axes = plt.subplots(1, 4, figsize=(16, 4))

axes[0].imshow(moving_original, cmap="gray", vmin=0, vmax=1)
axes[0].set_title("Moving MRI")

axes[1].imshow(fixed_original, cmap="gray", vmin=0, vmax=1)
axes[1].set_title("Fixed MRI")

axes[2].imshow(warped_image, cmap="gray", vmin=0, vmax=1)
axes[2].set_title("Warped MRI (Trained)")

flow_magnitude = np.sqrt(flow_np[0]**2 + flow_np[1]**2)
im = axes[3].imshow(flow_magnitude, cmap="magma")
axes[3].set_title("Deformation Magnitude")
fig.colorbar(im, ax=axes[3], fraction=0.046)

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()

# Figure 2: Predicted displacement field

height, width = flow_np.shape[1:]

# Create coordinate grid
y, x = np.mgrid[0:height, 0:width]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Displacement field alone
axes[0].quiver(
    x, y,
    flow_np[1],
    -flow_np[0],
    color="red",
    angles="xy",
    scale_units="xy",
    scale=1
)

axes[0].set_title("Predicted Displacement Field")
axes[0].set_xlim(0, width)
axes[0].set_ylim(height, 0)
axes[0].set_aspect("equal")
axes[0].axis("off")

# Displacement field overlaid on fixed MRI
axes[1].imshow(fixed_original, cmap="gray", origin="upper")

axes[1].quiver(
    x, y,
    flow_np[1],
    -flow_np[0],
    color="red",
    angles="xy",
    scale_units="xy",
    scale=1
)

axes[1].set_title("Displacement Field Overlaid on Fixed MRI")
axes[1].set_xlim(0, width)
axes[1].set_ylim(height, 0)
axes[1].set_aspect("equal")
axes[1].axis("off")

plt.tight_layout()
plt.show()

# Figure 3: Predicted deformation field: phi(x) = x + u(x)

height, width = flow_np.shape[1:]

# Regular grid (identity transform), then add displacement
y, x = np.mgrid[0:height, 0:width].astype(float)
phi_y = y + flow_np[0]
phi_x = x + flow_np[1]

step = 4  # grid line spacing in pixels

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Deformation field alone
for row in range(0, height, step):
    axes[0].plot(phi_x[row, :], phi_y[row, :], color="red", lw=0.6)
for col in range(0, width, step):
    axes[0].plot(phi_x[:, col], phi_y[:, col], color="red", lw=0.6)

axes[0].set_title("Predicted Deformation Field")

# Deformation field overlaid on moving MRI
axes[1].imshow(moving_original, cmap="gray", vmin=0, vmax=1)
for row in range(0, height, step):
    axes[1].plot(phi_x[row, :], phi_y[row, :], color="red", lw=0.6)
for col in range(0, width, step):
    axes[1].plot(phi_x[:, col], phi_y[:, col], color="red", lw=0.6)

axes[1].set_title("Deformation Field Overlaid on Moving MRI")

for ax in axes:
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_aspect("equal")
    ax.axis("off")

plt.tight_layout()
plt.show()

# Figure 4: Determinant-of-Jacobian map
fig, ax = plt.subplots(figsize=(6, 5))

im = ax.imshow(jacobian, cmap="coolwarm")
ax.set_title("Determinant of Jacobian Map")
ax.axis("off")

fig.colorbar(im, ax=ax, fraction=0.046, label="Determinant")

plt.tight_layout()
plt.show()

# Figure 5: Original and deformed segmentation masks
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

axes[0].imshow(moving_mask, cmap="tab10", vmin=0, vmax=4)
axes[0].set_title("Original Moving Mask")

axes[1].imshow(fixed_mask, cmap="tab10", vmin=0, vmax=4)
axes[1].set_title("Fixed Ground-Truth Mask")

axes[2].imshow(warped_mask, cmap="tab10", vmin=0, vmax=4)
axes[2].set_title("Warped Moving Mask")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()
