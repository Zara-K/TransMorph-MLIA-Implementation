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

moving_original = images[0, 0]
fixed_original = images[0, 1]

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

# Visualize the results.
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
