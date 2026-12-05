
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split


class BrainMRIDataset(Dataset):
    """
    Dataset for 2D unsupervised brain MRI registration.

    Assumes:
        Channel 0 = moving MRI
        Channel 1 = fixed MRI

    Input array shape: (N, 2, 100, 76)
    Output tensors: (1, 128, 128) per image
    """

    def __init__(self, data_path):
        self.data_path = Path(data_path)

        self.images = np.load(
            self.data_path,
            mmap_mode="r"
        )

        if self.images.ndim != 4 or self.images.shape[1] != 2:
            raise ValueError(
                f"Expected (N, 2, H, W), got {self.images.shape}"
            )

        print(f"Loaded {len(self.images)} MRI pairs")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        pair = np.array(self.images[idx], dtype=np.float32, copy=True)

        moving = torch.from_numpy(pair[0]).unsqueeze(0)
        fixed = torch.from_numpy(pair[1]).unsqueeze(0)

        # Pad 100 x 76 to 128 x 128.
        # F.pad order: left, right, top, bottom.
        padding = (26, 26, 14, 14)

        moving = F.pad(moving, padding)
        fixed = F.pad(fixed, padding)

        return moving, fixed


def create_dataloaders(data_path, batch_size=4, seed=42):
    dataset = BrainMRIDataset(data_path)

    # 90% training, 10% validation.
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size

    generator = torch.Generator().manual_seed(seed)

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=generator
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

    print(f"Training pairs: {train_size}")
    print(f"Validation pairs: {val_size}")

    return train_loader, val_loader


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]

    data_path = (
        project_root
        / "datasets"
        / "brain_mri"
        / "brain_train_image_final.npy"
    )

    train_loader, val_loader = create_dataloaders(data_path)

    moving, fixed = next(iter(train_loader))

    print("Moving batch:", moving.shape)
    print("Fixed batch:", fixed.shape)
    print("Moving range:", moving.min().item(), moving.max().item())
    print("Fixed range:", fixed.min().item(), fixed.max().item())
