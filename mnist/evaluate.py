"""
Evaluate MNIST-trained TransMorph2D on:
1. MNIST validation images (in-domain)
2. Quick Draw test images (unseen domain)
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from dataset import create_dataloaders, create_test_loader, IMAGE_SIZE
from train import get_device

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "TransMorph code" / "RaFD" / "TransMorph2D"
sys.path.insert(0, str(MODEL_DIR))

from models.TransMorph import TransMorph, SpatialTransformer
from models.configs_TransMorph import get_2DTransMorph_config


def dice_score(pred, target):
    pred = pred.astype(bool)
    target = target.astype(bool)

    denominator = pred.sum() + target.sum()
    if denominator == 0:
        return np.nan

    intersection = np.logical_and(pred, target).sum()
    return 2.0 * intersection / denominator


def hausdorff_distance(pred, target):
    pts_pred = np.argwhere(pred)
    pts_target = np.argwhere(target)

    if len(pts_pred) == 0 and len(pts_target) == 0:
        return 0.0

    if len(pts_pred) == 0 or len(pts_target) == 0:
        return np.inf

    d1 = cKDTree(pts_target).query(pts_pred)[0].max()
    d2 = cKDTree(pts_pred).query(pts_target)[0].max()

    return float(max(d1, d2))


def jacobian_metrics(flow):
    # Channel 0 = vertical displacement
    # Channel 1 = horizontal displacement
    u = flow[0, 0]
    v = flow[0, 1]

    du_dy, du_dx = torch.gradient(u)
    dv_dy, dv_dx = torch.gradient(v)

    det_jac = (
        (1 + du_dy) * (1 + dv_dx)
        - du_dx * dv_dy
    )

    mean_det = det_jac.mean().item()
    negative_percent = (
        (det_jac <= 0).float().mean().item() * 100
    )

    return mean_det, negative_percent


def summarize(name, before, after, higher_is_better):
    before = np.asarray(before)
    after = np.asarray(after)

    valid = np.isfinite(before) & np.isfinite(after)

    before = before[valid]
    after = after[valid]

    if len(before) == 0:
        print(f"{name}: No valid pairs")
        return

    improvement = (
        after - before if higher_is_better
        else before - after
    )

    improved = (
        after > before if higher_is_better
        else after < before
    )

    print(f"\n{name}:")
    print(f"Mean before: {before.mean():.6f}")
    print(f"Mean after:  {after.mean():.6f}")
    print(f"Mean improvement: {improvement.mean():+.6f}")
    print(f"Pairs improved: {improved.sum()}/{len(before)}")


def evaluate_dataset(model, loader, device, name):
    print(f"\n {name}")

    mask_transformer = SpatialTransformer(
        (IMAGE_SIZE, IMAGE_SIZE), mode="nearest"
    ).to(device)

    results = {
        "mse_before": [],
        "mse_after": [],
        "dice_before": [],
        "dice_after": [],
        "hd_before": [],
        "hd_after": [],
        "det_jac": [],
        "neg_jac": [],
    }

    threshold = 0.5

    model.eval()

    with torch.no_grad():
        for i, (moving, fixed) in enumerate(loader):
            moving = moving.to(device)
            fixed = fixed.to(device)

            warped, flow = model(
                torch.cat([moving, fixed], dim=1)
            )

            # Image similarity
            mse_before = F.mse_loss(moving, fixed).item()
            mse_after = F.mse_loss(warped, fixed).item()

            # Binary foreground masks
            moving_mask = (moving > threshold).float()
            fixed_mask = (fixed > threshold).float()

            warped_mask = mask_transformer(
                moving_mask, flow
            )

            moving_np = moving_mask[0, 0].cpu().numpy() > 0.5
            fixed_np = fixed_mask[0, 0].cpu().numpy() > 0.5
            warped_np = warped_mask[0, 0].cpu().numpy() > 0.5

            # Registration accuracy
            dice_before = dice_score(moving_np, fixed_np)
            dice_after = dice_score(warped_np, fixed_np)

            hd_before = hausdorff_distance(moving_np, fixed_np)
            hd_after = hausdorff_distance(warped_np, fixed_np)

            # Transformation quality
            mean_det, negative_percent = jacobian_metrics(flow)

            values = {
                "mse_before": mse_before,
                "mse_after": mse_after,
                "dice_before": dice_before,
                "dice_after": dice_after,
                "hd_before": hd_before,
                "hd_after": hd_after,
                "det_jac": mean_det,
                "neg_jac": negative_percent,
            }

            for key, value in values.items():
                results[key].append(value)

            print(
                f"Pair {i+1:03d}: "
                f"Dice {dice_before:.4f} -> {dice_after:.4f}, "
                f"HD {hd_before:.4f} -> {hd_after:.4f}"
            )

    print(f"\nFINAL RESULTS — {name}")
    print(f"Number of pairs: {len(loader.dataset)}")

    summarize(
        "MSE",
        results["mse_before"],
        results["mse_after"],
        higher_is_better=False
    )

    summarize(
        "Dice",
        results["dice_before"],
        results["dice_after"],
        higher_is_better=True
    )

    summarize(
        "Hausdorff",
        results["hd_before"],
        results["hd_after"],
        higher_is_better=False
    )

    print("\nJACOBIAN:")
    print(f"Mean DetJac: {np.mean(results['det_jac']):.4f}")
    print(
        f"Mean negative Jacobian: "
        f"{np.mean(results['neg_jac']):.2f}%"
    )

    return results


def main():
    device = get_device()
    print("Using device:", device)

    # MNIST in-domain validation
    _, mnist_val_loader = create_dataloaders(
        PROJECT_ROOT / "datasets" / "mnist",
        batch_size=1,
        seed=42
    )

    # Quick Draw unseen-domain test
    quickdraw_loader = create_test_loader(
        PROJECT_ROOT / "datasets" / "google_quickdraw",
        batch_size=1,
        seed=42
    )

    config = get_2DTransMorph_config()
    config.img_size = (IMAGE_SIZE, IMAGE_SIZE)

    model = TransMorph(config).to(device)

    checkpoint_path = (
        PROJECT_ROOT
        / "mnist"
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

    print("Loaded:", checkpoint_path.name)

    # Same model, same metrics, different image domains.
    evaluate_dataset(
        model, mnist_val_loader, device,
        "MNIST Validation (In Domain)"
    )

    evaluate_dataset(
        model, quickdraw_loader, device,
        "Quick Draw Test (Cross-Domain)"
    )


if __name__ == "__main__":
    main()
