import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam

from dataset import create_dataloaders

# Locate original TransMorph2D code.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "TransMorph code" / "RaFD" / "TransMorph2D"
sys.path.insert(0, str(MODEL_DIR))

from models.TransMorph import TransMorph
from models.configs_TransMorph import get_2DTransMorph_config
import losses


def main():
    # Settings can be changed from the command line, e.g.
    # python brain_mri/train.py --epochs 10 --smooth 0.01 --run_name lambda0.01
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--smooth", type=float, default=0.1)
    parser.add_argument("--loss", default="mse", choices=["mse", "ncc", "ssim"])
    parser.add_argument("--run_name", default="baseline")
    args = parser.parse_args()

    # Use the GPU on Rivanna, MPS on a Mac, otherwise CPU.
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print("Using device:", device)
    print("Run settings:", vars(args))

    batch_size = 4
    epochs = args.epochs
    learning_rate = args.lr
    smoothness_weight = args.smooth

    data_path = (
        PROJECT_ROOT
        / "datasets"
        / "brain_mri"
        / "brain_train_image_final.npy"
    )

    train_loader, val_loader = create_dataloaders(
        data_path, batch_size=batch_size
    )

    config = get_2DTransMorph_config()
    config.img_size = (128, 128)

    model = TransMorph(config).to(device)

    optimizer = Adam(
        model.parameters(),
        lr=learning_rate
    )

    if args.loss == "ncc":
        similarity_loss = losses.NCC_vxm()
    elif args.loss == "ssim":
        similarity_loss = losses.SSIM_loss(if_MS=False)
    else:
        similarity_loss = nn.MSELoss()

    smoothness_loss = losses.Grad("l2")

    # Each run saves to its own folder so runs don't overwrite each other.
    checkpoint_dir = PROJECT_ROOT / "brain_mri" / "checkpoints" / args.run_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()

    for epoch in range(epochs):
        model.train()

        total_train_loss = 0.0

        for batch_idx, (moving, fixed) in enumerate(train_loader):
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

            if (batch_idx + 1) % 50 == 0:
                print(
                    f"Epoch {epoch+1}/{epochs}, "
                    f"Batch {batch_idx+1}/{len(train_loader)}, "
                    f"Loss: {loss.item():.6f}"
                )

        avg_train_loss = total_train_loss / len(train_loader)

        model.eval()
        total_val_loss = 0.0

        with torch.no_grad():
            for moving, fixed in val_loader:
                moving = moving.to(device)
                fixed = fixed.to(device)

                model_input = torch.cat([moving, fixed], dim=1)

                warped, flow = model(model_input)

                sim = similarity_loss(warped, fixed)
                reg = smoothness_loss(flow, None)

                loss = sim + smoothness_weight * reg

                total_val_loss += loss.item()

        avg_val_loss = total_val_loss / len(val_loader)

        elapsed_min = (time.time() - start_time) / 60

        print(
            f"Epoch {epoch+1}/{epochs} complete | "
            f"Train loss: {avg_train_loss:.6f} | "
            f"Val loss: {avg_val_loss:.6f} | "
            f"Elapsed: {elapsed_min:.1f} min"
        )

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss,
                "settings": vars(args),
            },
            checkpoint_dir / f"transmorph_epoch_{epoch+1}.pth"
        )

    total_min = (time.time() - start_time) / 60
    print(f"Training completed successfully! Total time: {total_min:.1f} min")


if __name__ == "__main__":
    main()