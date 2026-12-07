"""
Evaluate the MNIST-trained TransMorph on the Quick Draw test set.

The model never sees Quick Draw during training, so this measures how
well registration learned on digits transfers to sketches.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from dataset import create_test_loader, IMAGE_SIZE
from train import get_device

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "TransMorph code" / "RaFD" / "TransMorph2D"
sys.path.insert(0, str(MODEL_DIR))

from models.TransMorph import TransMorph, SpatialTransformer
from models.configs_TransMorph import get_2DTransMorph_config


def dice_score(pred, target):
    """Dice overlap between two binary drawing masks."""
    pred = pred.astype(bool)
    target = target.astype(bool)

    intersection = np.logical_and(pred, target).sum()
    denominator = pred.sum() + target.sum()

    if denominator == 0:
        return np.nan

    return 2.0 * intersection / denominator


def hausdorff_distance(pred, target):
    """Symmetric Hausdorff distance in pixels."""
    pts_pred = np.argwhere(pred)
    pts_target = np.argwhere(target)

    if len(pts_pred) == 0 and len(pts_target) == 0:
        return 0.0

    if len(pts_pred) == 0 or len(pts_target) == 0:
        return np.inf

    d_pred_to_target = cKDTree(pts_target).query(pts_pred, k=1)[0].max()
    d_target_to_pred = cKDTree(pts_pred).query(pts_target, k=1)[0].max()

    return float(max(d_pred_to_target, d_target_to_pred))


def jacobian_metrics(flow):
    """
    Channel 0 = vertical (row) displacement.
    Channel 1 = horizontal (column) displacement.
    """
    u = flow[0, 0]
    v = flow[0, 1]

    du_dy, du_dx = torch.gradient(u)
    dv_dy, dv_dx = torch.gradient(v)

    det_jac = (1 + du_dy) * (1 + dv_dx) - du_dx * dv_dy

    mean_det_jac = det_jac.mean().item()
    negative_percent = (det_jac <= 0).float().mean().item() * 100

    return mean_det_jac, negative_percent


def summarize(name, before, after, higher_is_better, decimals=4):
    """Print mean before/after, mean improvement and pairs improved."""
    before = np.array(before)
    after = np.array(after)

    valid = np.isfinite(before) & np.isfinite(after)
    before = before[valid]
    after = after[valid]

    if len(before) == 0:
        print(f"\n{name}: no valid pairs")
        return

    improvement = after - before if higher_is_better else before - after
    improved = (after > before) if higher_is_better else (after < before)

    print(f"\n{name}:")
    print(f"Mean {name} before: {before.mean():.{decimals}f}")
    print(f"Mean {name} after:  {after.mean():.{decimals}f}")
    print(f"Mean improvement: {improvement.mean():+.{decimals}f}")
    print(f"Pairs improved: {improved.sum()}/{len(before)}")


def main():
    device = get_device()
    print("Using device:", device)

    test_loader = create_test_loader(
        PROJECT_ROOT / "datasets" / "google_quickdraw",
        batch_size=1,
        seed=42
    )

    config = get_2DTransMorph_config()
    config.img_size = (IMAGE_SIZE, IMAGE_SIZE)

    model = TransMorph(config).to(device)

    checkpoint_path = (
        PROJECT_ROOT / "mnist" / "checkpoints" / "transmorph_epoch_2.pth"
    )

    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Loaded:", checkpoint_path.name)

    # Nearest-neighbor warping keeps the masks binary.
    mask_transformer = SpatialTransformer(
        (IMAGE_SIZE, IMAGE_SIZE), mode="nearest"
    ).to(device)

    # Foreground threshold for normalized grayscale drawings.
    threshold = 0.5

    results = {
        "mse_before": [], "mse_after": [],
        "dice_before": [], "dice_after": [],
        "hd_before": [], "hd_after": [],
        "det_jac": [], "neg_jac": [],
    }

    with torch.no_grad():
        for i, (moving, fixed) in enumerate(test_loader):
            moving = moving.to(device)
            fixed = fixed.to(device)

            warped, flow = model(torch.cat([moving, fixed], dim=1))

            # 1. Image similarity
            mse_before = F.mse_loss(moving, fixed).item()
            mse_after = F.mse_loss(warped, fixed).item()

            # 2. Binary foreground masks, moving mask warped by the flow
            moving_mask = (moving > threshold).float()
            warped_mask = mask_transformer(moving_mask, flow)

            moving_np = moving_mask[0, 0].cpu().numpy() > 0.5
            fixed_np = fixed[0, 0].cpu().numpy() > threshold
            warped_np = warped_mask[0, 0].cpu().numpy() > 0.5

            # 3. Dice and Hausdorff
            dice_before = dice_score(moving_np, fixed_np)
            dice_after = dice_score(warped_np, fixed_np)

            hd_before = hausdorff_distance(moving_np, fixed_np)
            hd_after = hausdorff_distance(warped_np, fixed_np)

            # 4. Jacobian determinant (folding check)
            det_jac, neg_jac = jacobian_metrics(flow)

            for key, value in [
                ("mse_before", mse_before), ("mse_after", mse_after),
                ("dice_before", dice_before), ("dice_after", dice_after),
                ("hd_before", hd_before), ("hd_after", hd_after),
                ("det_jac", det_jac), ("neg_jac", neg_jac),
            ]:
                results[key].append(value)

            print(
                f"Pair {i + 1:03d}: "
                f"MSE {mse_before:.4f} -> {mse_after:.4f}, "
                f"Dice {dice_before:.4f} -> {dice_after:.4f}, "
                f"Hausdorff {hd_before:.4f} -> {hd_after:.4f}, "
                f"DetJac {det_jac:.4f}, "
                f"Negative Jac {neg_jac:.2f}%"
            )

    print("\n MNIST -> QUICK DRAW TEST RESULTS ")
    print(f"Number of test pairs: {len(results['mse_before'])}")

    summarize("MSE", results["mse_before"], results["mse_after"],
              higher_is_better=False, decimals=6)
    summarize("Dice", results["dice_before"], results["dice_after"],
              higher_is_better=True)
    summarize("Hausdorff", results["hd_before"], results["hd_after"],
              higher_is_better=False)

    print("\nJACOBIAN:")
    print(f"Mean DetJac: {np.mean(results['det_jac']):.4f}")
    print(f"Mean negative Jacobian: {np.mean(results['neg_jac']):.2f}%")


if __name__ == "__main__":
    main()
