import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dataset import create_dataloaders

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

    # Efficient nearest-neighbor distances.
    from scipy.spatial import cKDTree

    tree_pred = cKDTree(pts_pred)
    tree_target = cKDTree(pts_target)

    d_pred_to_target = tree_target.query(
        pts_pred, k=1
    )[0].max()

    d_target_to_pred = tree_pred.query(
        pts_target, k=1
    )[0].max()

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

    det_jac = (
        (1 + du_dy) * (1 + dv_dx)
        - du_dx * dv_dy
    )

    mean_det_jac = det_jac.mean().item()
    negative_percent = (
        (det_jac <= 0).float().mean().item() * 100
    )

    return det_jac, mean_det_jac, negative_percent


def main():
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print("Using device:", device)

    data_dir = PROJECT_ROOT / "datasets" / "google_quickdraw"

    _, val_loader = create_dataloaders(
        data_dir, batch_size=1, seed=42
    )

    config = get_2DTransMorph_config()
    config.img_size = (128, 128)

    model = TransMorph(config).to(device)

    checkpoint_path = (
        PROJECT_ROOT
        / "quickdraw"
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

    # Same spatial transformer used by the MRI evaluator.
    mask_transformer = SpatialTransformer(
        (128, 128), mode="nearest"
    ).to(device)

    before_mse_scores = []
    after_mse_scores = []

    before_dice_scores = []
    after_dice_scores = []

    before_hausdorff_scores = []
    after_hausdorff_scores = []

    mean_det_jac_scores = []
    negative_jacobian_percents = []

    # Foreground threshold for normalized grayscale drawings.
    threshold = 0.5

    with torch.no_grad():
        for i, (moving, fixed) in enumerate(val_loader):
            moving = moving.to(device)
            fixed = fixed.to(device)

            model_input = torch.cat(
                [moving, fixed], dim=1
            )

            warped_image, flow = model(model_input)

            # ----------------------------------------
            # 1. MSE
            # ----------------------------------------
            mse_before = F.mse_loss(
                moving, fixed
            ).item()

            mse_after = F.mse_loss(
                warped_image, fixed
            ).item()

            before_mse_scores.append(mse_before)
            after_mse_scores.append(mse_after)

            # ----------------------------------------
            # 2. Binary foreground masks
            # ----------------------------------------
            moving_mask = (moving > threshold).float()
            fixed_mask = (fixed > threshold).float()

            # Warp moving mask with nearest-neighbor
            # interpolation to preserve binary labels.
            warped_mask = mask_transformer(
                moving_mask, flow
            )

            original_mask_np = (
                moving_mask[0, 0].cpu().numpy() > 0.5
            )

            fixed_mask_np = (
                fixed_mask[0, 0].cpu().numpy() > 0.5
            )

            warped_mask_np = (
                warped_mask[0, 0].cpu().numpy() > 0.5
            )

            # ----------------------------------------
            # 3. Dice
            # ----------------------------------------
            before_dice = dice_score(
                original_mask_np, fixed_mask_np
            )

            after_dice = dice_score(
                warped_mask_np, fixed_mask_np
            )

            before_dice_scores.append(before_dice)
            after_dice_scores.append(after_dice)

            # ----------------------------------------
            # 4. Hausdorff
            # ----------------------------------------
            before_h = hausdorff_distance(
                original_mask_np, fixed_mask_np
            )

            after_h = hausdorff_distance(
                warped_mask_np, fixed_mask_np
            )

            before_hausdorff_scores.append(before_h)
            after_hausdorff_scores.append(after_h)

            # ----------------------------------------
            # 5. Jacobian determinant
            # ----------------------------------------
            det_jac, mean_det_jac, negative_percent = (
                jacobian_metrics(flow)
            )

            mean_det_jac_scores.append(mean_det_jac)
            negative_jacobian_percents.append(
                negative_percent
            )

            print(
                f"Pair {i+1:02d}: "
                f"MSE {mse_before:.4f} -> {mse_after:.4f}, "
                f"Dice {before_dice:.4f} -> {after_dice:.4f}, "
                f"Hausdorff {before_h:.4f} -> {after_h:.4f}, "
                f"DetJac {mean_det_jac:.4f}, "
                f"Negative Jac {negative_percent:.2f}%"
            )

    # Convert to NumPy arrays.
    before_mse_scores = np.array(before_mse_scores)
    after_mse_scores = np.array(after_mse_scores)

    before_dice_scores = np.array(before_dice_scores)
    after_dice_scores = np.array(after_dice_scores)

    before_hausdorff_scores = np.array(
        before_hausdorff_scores
    )
    after_hausdorff_scores = np.array(
        after_hausdorff_scores
    )

    mean_det_jac_scores = np.array(mean_det_jac_scores)
    negative_jacobian_percents = np.array(
        negative_jacobian_percents
    )

    # Only compare valid, finite paired scores.
    valid_dice = (
        np.isfinite(before_dice_scores)
        & np.isfinite(after_dice_scores)
    )

    valid_hausdorff = (
        np.isfinite(before_hausdorff_scores)
        & np.isfinite(after_hausdorff_scores)
    )

    print("\n QUICK DRAW FINAL RESULTS ")
    print(f"Number of validation pairs: {len(before_mse_scores)}")

    print("\nMSE:")
    print(f"Mean MSE before: {before_mse_scores.mean():.6f}")
    print(f"Mean MSE after:  {after_mse_scores.mean():.6f}")
    print(
        f"Mean improvement (MSE): "
        f"{np.mean(before_mse_scores - after_mse_scores):+.6f}"
    )
    print(
        f"Pairs improved (MSE): "
        f"{np.sum(after_mse_scores < before_mse_scores)}"
        f"/{len(before_mse_scores)}"
    )

    print("\nDICE:")
    if valid_dice.any():
        print(
            f"Mean Dice before: "
            f"{before_dice_scores[valid_dice].mean():.4f}"
        )
        print(
            f"Mean Dice after:  "
            f"{after_dice_scores[valid_dice].mean():.4f}"
        )
        print(
            f"Mean improvement (Dice): "
            f"{np.mean(after_dice_scores[valid_dice] - before_dice_scores[valid_dice]):+.4f}"
        )
        print(
            f"Pairs improved (Dice): "
            f"{np.sum(after_dice_scores[valid_dice] > before_dice_scores[valid_dice])}"
            f"/{valid_dice.sum()}"
        )

    print("\nHAUSDORFF:")
    if valid_hausdorff.any():
        print(
            f"Mean Hausdorff before: "
            f"{before_hausdorff_scores[valid_hausdorff].mean():.4f}"
        )
        print(
            f"Mean Hausdorff after:  "
            f"{after_hausdorff_scores[valid_hausdorff].mean():.4f}"
        )
        print(
            f"Mean improvement (Hausdorff): "
            f"{np.mean(before_hausdorff_scores[valid_hausdorff] - after_hausdorff_scores[valid_hausdorff]):+.4f}"
        )
        print(
            f"Pairs improved (Hausdorff): "
            f"{np.sum(after_hausdorff_scores[valid_hausdorff] < before_hausdorff_scores[valid_hausdorff])}"
            f"/{valid_hausdorff.sum()}"
        )

    print("\nJACOBIAN:")
    print(
        f"Mean DetJac: "
        f"{np.mean(mean_det_jac_scores):.4f}"
    )
    print(
        f"Mean negative Jacobian: "
        f"{np.mean(negative_jacobian_percents):.2f}%"
    )



if __name__ == "__main__":
    main()
