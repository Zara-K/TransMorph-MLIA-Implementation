import sys
from pathlib import Path

import torch

# Import the original authors' 2D implementation.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "TransMorph code" / "RaFD" / "TransMorph2D"
sys.path.insert(0, str(MODEL_DIR))

from models.TransMorph import TransMorph
from models.configs_TransMorph import get_2DTransMorph_config


def main():
    # Use CPU for the first compatibility test.
    device = torch.device("cpu")

    config = get_2DTransMorph_config()
    config.img_size = (128, 128)

    model = TransMorph(config).to(device)
    model.eval()

    # Simulate one pair of grayscale MRI images.
    moving = torch.rand(1, 1, 128, 128, device=device)
    fixed = torch.rand(1, 1, 128, 128, device=device)

    # TransMorph expects [batch, 2, height, width].
    model_input = torch.cat([moving, fixed], dim=1)

    print("Input shape:", model_input.shape)

    with torch.no_grad():
        output = model(model_input)

    if isinstance(output, (tuple, list)):
        for i, tensor in enumerate(output):
            print(f"Output {i} shape:", tensor.shape)
    else:
        print("Output shape:", output.shape)

    print("Forward pass successful!")


if __name__ == "__main__":
    main()
