import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# Import the original authors' 2D implementation.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = (
    PROJECT_ROOT
    / "TransMorph code"
    / "RaFD"
    / "TransMorph2D"
)

sys.path.insert(0, str(MODEL_DIR))

from models.TransMorph import TransMorph
from models.configs_TransMorph import get_2DTransMorph_config


def main():
   # Use CPU for the initial compatibility test.
    device = torch.device("cpu")

    print("Using device:", device)

    config = get_2DTransMorph_config()

    # Our MRI images will be padded to 128 x 128.
    config.img_size = (128, 128)

    model = TransMorph(config).to(device)
    model.eval()

    data_path = (
        PROJECT_ROOT
        / "datasets"
        / "brain_mri"
        / "brain_test_image_for_registration.npy"
    )

    images = np.load(data_path)

    print("Dataset shape:", images.shape)

    # First registration pair:
    # Channel 0 = moving image (provisional)
    # Channel 1 = fixed image (provisional)

    moving = torch.from_numpy(
        images[0, 0]
    ).float().unsqueeze(0).unsqueeze(0)

    fixed = torch.from_numpy(
        images[0, 1]
    ).float().unsqueeze(0).unsqueeze(0)

    # F.pad order: left, right, top, bottom
    padding = (26, 26, 14, 14)

    moving = F.pad(moving, padding).to(device)
    fixed = F.pad(fixed, padding).to(device)

    print("Moving image shape:", moving.shape)
    print("Fixed image shape:", fixed.shape)

    model_input = torch.cat(
        [moving, fixed],
        dim=1
    )

    print("Input shape:", model_input.shape)

    with torch.no_grad():
        output = model(model_input)


    if isinstance(output, (tuple, list)):

        for i, tensor in enumerate(output):
            print(
                f"Output {i} shape:",
                tensor.shape
            )

    else:
        print("Output shape:", output.shape)

    print("Forward pass successful!")


if __name__ == "__main__":
    main()
