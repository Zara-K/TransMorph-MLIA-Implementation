from pathlib import Path
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode


class QuickDrawDataset(Dataset):
    def __init__(self, data_dir, seed=42):
        self.image_paths = sorted(Path(data_dir).glob("*/*.png"))
        self.seed = seed

        if not self.image_paths:
            raise ValueError("No Quick Draw PNG images found.")

        print(f"Loaded {len(self.image_paths)} Quick Draw images")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("L")
        image = image.resize((128, 128), Image.Resampling.BILINEAR)

        fixed = TF.to_tensor(image)

        # Deterministic synthetic transformation per image.
        rng = random.Random(self.seed + idx)

        angle = rng.uniform(-15, 15)
        translate = [
            rng.randint(-10, 10),
            rng.randint(-10, 10)
        ]

        moving = TF.affine(
            fixed,
            angle=angle,
            translate=translate,
            scale=1.0,
            shear=[0.0, 0.0],
            interpolation=InterpolationMode.BILINEAR,
            fill=0.0
        )

        return moving, fixed


def create_dataloaders(data_dir, batch_size=4, seed=42):
    dataset = QuickDrawDataset(data_dir, seed=seed)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    generator = torch.Generator().manual_seed(seed)

    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size], generator=generator
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    print(f"Training images: {train_size}")
    print(f"Validation images: {val_size}")

    return train_loader, val_loader


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "datasets" / "google_quickdraw"

    train_loader, val_loader = create_dataloaders(data_dir)

    moving, fixed = next(iter(train_loader))

    print("Moving batch:", moving.shape)
    print("Fixed batch:", fixed.shape)
    print("Moving range:", moving.min().item(), moving.max().item())
    print("Fixed range:", fixed.min().item(), fixed.max().item())