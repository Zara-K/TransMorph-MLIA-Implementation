from pathlib import Path
import random

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

# Model input size. MNIST PNGs are 64 x 64, so they are resized
# to 128 x 128 (same as the quickdraw pipeline).
IMAGE_SIZE = 128

# Range of the synthetic affine transformation used to create
# the moving image (same as the quickdraw pipeline).
MAX_ROTATION = 15      # degrees
MAX_TRANSLATION = 10   # pixels, at 128 x 128


class AffinePairDataset(Dataset):
    """
    Unsupervised registration pairs made from single images.

    fixed  = the original image, resized to 128 x 128
    moving = the fixed image after a random rotation and translation

    The transformation for each image is seeded by its index, so the
    same image always gives the same pair.

    Output tensors: (1, 128, 128) each, values in [0, 1].
    
    """

    def __init__(self, image_paths, seed=42, name="images"):
        self.image_paths = list(image_paths)
        self.seed = seed

        if not self.image_paths:
            raise ValueError(f"No {name} PNG images found.")

        print(f"Loaded {len(self.image_paths)} {name} images")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("L")
        image = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR
        )

        fixed = TF.to_tensor(image)

        rng = random.Random(self.seed + idx)

        angle = rng.uniform(-MAX_ROTATION, MAX_ROTATION)
        translate = [
            rng.randint(-MAX_TRANSLATION, MAX_TRANSLATION),
            rng.randint(-MAX_TRANSLATION, MAX_TRANSLATION)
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


def mnist_image_paths(data_dir):
    # Layout: datasets/mnist/<digit>_affined/type <n>/<id>.png
    return sorted(Path(data_dir).glob("*/*/*.png"))


def quickdraw_image_paths(data_dir):
    # Layout: datasets/google_quickdraw/<category>/<id>.png
    return sorted(Path(data_dir).glob("*/*.png"))


def create_dataloaders(data_dir, batch_size=4, seed=42):
    """MNIST training and validation loaders (80/20 split)."""
    dataset = AffinePairDataset(
        mnist_image_paths(data_dir), seed=seed, name="MNIST"
    )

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


def create_test_loader(data_dir, batch_size=1, seed=42):
    """Quick Draw test loader: every image, none used in training."""
    dataset = AffinePairDataset(
        quickdraw_image_paths(data_dir), seed=seed, name="Quick Draw"
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]

    train_loader, val_loader = create_dataloaders(
        project_root / "datasets" / "mnist"
    )
    test_loader = create_test_loader(
        project_root / "datasets" / "google_quickdraw"
    )

    moving, fixed = next(iter(train_loader))

    print("Moving batch:", moving.shape)
    print("Fixed batch:", fixed.shape)
    print("Moving range:", moving.min().item(), moving.max().item())
    print("Fixed range:", fixed.min().item(), fixed.max().item())
    print("Test pairs:", len(test_loader.dataset))
