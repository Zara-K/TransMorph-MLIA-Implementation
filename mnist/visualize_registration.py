import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from dataset import (
    create_dataloaders,
    create_test_loader,
    IMAGE_SIZE,
)
from train import get_device

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = (
    PROJECT_ROOT / "TransMorph code" / "RaFD" / "TransMorph2D"
)
sys.path.insert(0, str(MODEL_DIR))

from models.TransMorph import TransMorph, SpatialTransformer
from models.configs_TransMorph import get_2DTransMorph_config


def jacobian_map(flow):
    """
    Determinant of the transformation Jacobian.

    Flow channel 0 = vertical (row) displacement.
    Flow channel 1 = horizontal (column) displacement.
    """
    u = flow[0, 0]
    v = flow[0, 1]

    du_dy, du_dx = torch.gradient(u)
    dv_dy, dv_dx = torch.gradient(v)

    det_jac = (
        (1 + du_dy) * (1 + dv_dx)
        - du_dx * dv_dy
    )

    return det_jac


def visualize_dataset(
    model,
    loader,
    device,
    domain,
    output_dir,
    example_indices,
):
    """Generate four registration figures for one domain."""

    mask_transformer = SpatialTransformer(
        (IMAGE_SIZE, IMAGE_SIZE),
        mode="nearest",
    ).to(device)

    model.eval()

    with torch.no_grad():
        for i, (moving, fixed) in enumerate(loader):
            if i not in example_indices:
                continue

            moving = moving.to(device)
            fixed = fixed.to(device)

            # Predict registration.
            warped, flow = model(
                torch.cat([moving, fixed], dim=1)
            )

            # Binary foreground masks.
            threshold = 0.5
            moving_mask = (moving > threshold).float()
            fixed_mask = (fixed > threshold).float()

            # Warp the moving mask with nearest-neighbor
            # interpolation to preserve binary labels.
            warped_mask = mask_transformer(
                moving_mask, flow
            )

            # Calculate Jacobian determinant map.
            det_jac = jacobian_map(flow)

            # Convert tensors to NumPy.
            moving_np = moving[0, 0].cpu().numpy()
            fixed_np = fixed[0, 0].cpu().numpy()
            warped_np = warped[0, 0].cpu().numpy()

            moving_mask_np = (
                moving_mask[0, 0].cpu().numpy()
            )
            fixed_mask_np = (
                fixed_mask[0, 0].cpu().numpy()
            )
            warped_mask_np = (
                warped_mask[0, 0].cpu().numpy()
            )

            flow_np = flow[0].cpu().numpy()
            det_np = det_jac.cpu().numpy()

            # Flow magnitude in pixels.
            magnitude = np.sqrt(
                flow_np[0] ** 2 + flow_np[1] ** 2
            )

            # Create 2 x 4 visualization.
            fig, axes = plt.subplots(
                2, 4, figsize=(16, 8)
            )

            panels = [
                (moving_np, "Moving image", "gray"),
                (fixed_np, "Fixed image", "gray"),
                (warped_np, "Registered image", "gray"),
                (
                    magnitude,
                    "Deformation magnitude (px)",
                    "viridis",
                ),
                (
                    moving_mask_np,
                    "Original moving mask",
                    "gray",
                ),
                (
                    fixed_mask_np,
                    "Fixed mask",
                    "gray",
                ),
                (
                    warped_mask_np,
                    "Deformed moving mask",
                    "gray",
                ),
                (
                    det_np,
                    "DetJac map",
                    "coolwarm",
                ),
            ]

            for ax, (image, title, cmap) in zip(
                axes.flat, panels
            ):
                kwargs = {}

                if title == "DetJac map":
                    # Consistent scale across all examples,
                    # centered on the identity value of 1.
                    kwargs["norm"] = TwoSlopeNorm(
                        vmin=0,
                        vcenter=1,
                        vmax=2,
                    )

                if title in [
                    "Moving image",
                    "Fixed image",
                    "Registered image",
                ]:
                    kwargs["vmin"] = 0
                    kwargs["vmax"] = 1

                if "mask" in title.lower():
                    kwargs["vmin"] = 0
                    kwargs["vmax"] = 1

                im = ax.imshow(
                    image,
                    cmap=cmap,
                    **kwargs,
                )

                ax.set_title(title, fontsize=11)
                ax.axis("off")

                if title in [
                    "Deformation magnitude (px)",
                    "DetJac map",
                ]:
                    fig.colorbar(
                        im,
                        ax=ax,
                        fraction=0.046,
                        pad=0.04,
                    )

            # Add arrows showing the predicted displacement
            # direction on the deformation magnitude panel.
            step = 12
            y, x = np.mgrid[
                0:IMAGE_SIZE:step,
                0:IMAGE_SIZE:step,
            ]

            axes[0, 3].quiver(
                x,
                y,
                flow_np[1, ::step, ::step],
                flow_np[0, ::step, ::step],
                color="white",
                angles="xy",
                scale_units="xy",
                scale=1,
                width=0.004,
                alpha=0.8,
            )

            domain_label = (
                "MNIST Validation (In-Domain)"
                if domain == "mnist"
                else "Quick Draw Test (Cross-Domain)"
            )

            fig.suptitle(
                "MNIST-trained TransMorph2D\n"
                f"{domain_label} — Example {i + 1}",
                fontsize=15,
            )

            plt.tight_layout(rect=[0, 0, 1, 0.94])

            save_path = (
                output_dir
                / f"{domain}_example_{i + 1:02d}.png"
            )

            plt.savefig(
                save_path,
                dpi=200,
                bbox_inches="tight",
            )
            plt.close(fig)

            print("Saved:", save_path)


def main():
    device = get_device()
    print("Using device:", device)

    # MNIST validation set: in-domain evaluation.
    _, mnist_val_loader = create_dataloaders(
        PROJECT_ROOT / "datasets" / "mnist",
        batch_size=1,
        seed=42,
    )

    # Quick Draw: unseen cross-domain test set.
    quickdraw_loader = create_test_loader(
        PROJECT_ROOT / "datasets" / "google_quickdraw",
        batch_size=1,
        seed=42,
    )

    # Initialize TransMorph2D.
    config = get_2DTransMorph_config()
    config.img_size = (IMAGE_SIZE, IMAGE_SIZE)

    model = TransMorph(config).to(device)

    # Load the MNIST-trained model.
    checkpoint_path = (
        PROJECT_ROOT
        / "mnist"
        / "checkpoints"
        / "transmorph_epoch_2.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )
    model.eval()

    print("Loaded:", checkpoint_path.name)

    # Save all figures under mnist/visualizations/.
    output_dir = (
        PROJECT_ROOT / "mnist" / "visualizations"
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Four reproducible examples per domain.
    example_indices = [0, 10, 20, 30]

    visualize_dataset(
        model=model,
        loader=mnist_val_loader,
        device=device,
        domain="mnist",
        output_dir=output_dir,
        example_indices=example_indices,
    )

    visualize_dataset(
        model=model,
        loader=quickdraw_loader,
        device=device,
        domain="quickdraw",
        output_dir=output_dir,
        example_indices=example_indices,
    )

    print("\nVisualization complete!")
    print("Figures saved to:", output_dir)


if __name__ == "__main__":
    main()