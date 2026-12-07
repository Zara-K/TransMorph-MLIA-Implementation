import sys
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

from dataset import create_dataloaders, IMAGE_SIZE

# Standard (2D) TransMorph from the original authors' code.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "TransMorph code" / "RaFD" / "TransMorph2D"
sys.path.insert(0, str(MODEL_DIR))

from models.TransMorph import TransMorph
from models.configs_TransMorph import get_2DTransMorph_config
import losses


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    # Reproducibility
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = get_device()
    print("Using device:", device)

    batch_size = 4
    epochs = 2
    learning_rate = 1e-4
    smoothness_weight = 0.1

    data_dir = PROJECT_ROOT / "datasets" / "mnist"

    train_loader, val_loader = create_dataloaders(
        data_dir, batch_size=batch_size, seed=42
    )

    config = get_2DTransMorph_config()
    config.img_size = (IMAGE_SIZE, IMAGE_SIZE)

    model = TransMorph(config).to(device)
    optimizer = Adam(model.parameters(), lr=learning_rate)

    # Loss = MSE(warped, fixed) + 0.1 * smoothness of the flow
    similarity_loss = nn.MSELoss()
    smoothness_loss = losses.Grad("l2")

    checkpoint_dir = PROJECT_ROOT / "mnist" / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        model.train()
        total_train_loss = 0.0

        for moving, fixed in train_loader:
            moving = moving.to(device)
            fixed = fixed.to(device)

            model_input = torch.cat([moving, fixed], dim=1)
            warped, flow = model(model_input)

            sim = similarity_loss(warped, fixed)
            reg = smoothness_loss(flow, None)
            loss = sim + smoothness_weight * reg

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)

        model.eval()
        total_val_loss = 0.0

        with torch.no_grad():
            for moving, fixed in val_loader:
                moving = moving.to(device)
                fixed = fixed.to(device)

                warped, flow = model(
                    torch.cat([moving, fixed], dim=1)
                )

                sim = similarity_loss(warped, fixed)
                reg = smoothness_loss(flow, None)
                total_val_loss += (
                    sim + smoothness_weight * reg
                ).item()

        avg_val_loss = total_val_loss / len(val_loader)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train loss: {avg_train_loss:.6f} | "
            f"Val loss: {avg_val_loss:.6f}"
        )

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss,
            },
            checkpoint_dir / f"transmorph_epoch_{epoch + 1}.pth"
        )

    print("MNIST training completed!")


if __name__ == "__main__":
    main()
