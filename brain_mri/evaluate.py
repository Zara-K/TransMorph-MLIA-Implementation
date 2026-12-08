import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "TransMorph code" / "RaFD" / "TransMorph2D"
sys.path.insert(0, str(MODEL_DIR))

from models.TransMorph import TransMorph, SpatialTransformer
from models.configs_TransMorph import get_2DTransMorph_config


def dice_score(pred, target, label):
    """Dice score for one anatomical label."""
    pred_mask = pred == label
    target_mask = target == label

    intersection = np.logical_and(pred_mask, target_mask).sum()
    denominator = pred_mask.sum() + target_mask.sum()

    if denominator == 0:
        return np.nan

    return 2.0 * intersection / denominator

def hausdorff_distance(pred, target, label):
    # Calculate Hausdorff distance for one anatomical label
    pts_pred = np.argwhere(pred == label)
    pts_target = np.argwhere(target == label)

    if len(pts_pred) == 0 and len(pts_target) == 0:
        return 0.0

    if len(pts_pred) == 0 or len(pts_target) == 0:
        return np.inf

    diff = pts_pred[:, np.newaxis, :] - pts_target[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff ** 2, axis=-1))

    d_pred_to_target = np.max(np.min(dist_matrix, axis=1))
    d_target_to_pred = np.max(np.min(dist_matrix, axis=0))

    return float(max(d_pred_to_target, d_target_to_pred))


def jacobian_metrics(flow):
    # channel 0 = vertical (row) displacement
    # channel 1 = horizontal (column) displacement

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
    # Choose which trained run to evaluate, e.g.
    # python brain_mri/evaluate.py --run_name lambda0.01 --epoch 10
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", default="baseline")
    parser.add_argument("--epoch", type=int, default=2)
    parser.add_argument(
        "--checkpoint", default=None,
        help="Optional full path to a checkpoint (overrides run_name/epoch)"
    )
    args = parser.parse_args()

    # Use the GPU on Rivanna, MPS on a Mac, otherwise CPU.
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print("Using device:", device)

    data_dir = PROJECT_ROOT / "datasets" / "brain_mri"

    images = np.load(
        data_dir / "brain_test_image_for_registration.npy"
    )
    masks = np.load(
        data_dir / "brain_test_label_for_registration.npy"
    )

    visualization_dir = PROJECT_ROOT / "brain_mri" / "visualization_data"
    visualization_dir.mkdir(parents=True, exist_ok=True)

    config = get_2DTransMorph_config()
    config.img_size = (128, 128)

    model = TransMorph(config).to(device)

    if args.checkpoint is not None:
        checkpoint_path = Path(args.checkpoint)
    else:
        checkpoint_path = (
            PROJECT_ROOT
            / "brain_mri"
            / "checkpoints"
            / args.run_name
            / f"transmorph_epoch_{args.epoch}.pth"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Loaded:", checkpoint_path)
    if "settings" in checkpoint:
        print("Run settings:", checkpoint["settings"])

    # Nearest-neighbor interpolation preserves segmentation labels.
    mask_transformer = SpatialTransformer(
        (128, 128), mode="nearest"
    ).to(device)

    before_scores = []
    after_scores = []

    before_hausdorff_scores = []
    after_hausdorff_scores = []
    mean_det_jac_scores = []
    negative_jacobian_percents = []

    with torch.no_grad():
        for i in range(len(images)):
            moving = torch.from_numpy(
                images[i, 0].astype(np.float32)
            )[None, None].to(device)

            fixed = torch.from_numpy(
                images[i, 1].astype(np.float32)
            )[None, None].to(device)

            moving_mask = torch.from_numpy(
                masks[i, 0].astype(np.float32)
            )[None, None].to(device)

            # Same padding used during training.
            padding = (26, 26, 14, 14)

            moving = F.pad(moving, padding)
            fixed = F.pad(fixed, padding)
            moving_mask = F.pad(moving_mask, padding)

            model_input = torch.cat([moving, fixed], dim=1)

            warped_image, flow = model(model_input)

            # Calculate Jacobian metrics for image pair
            det_jac, mean_det_jac, negative_percent = jacobian_metrics(flow)

            # Crop out padding to match original image dimensions
            det_jac = det_jac[14:114, 26:102]

            # Recalculate metrics on the cropped region
            mean_det_jac = det_jac.mean().item()
            negative_percent = (det_jac < 0).float().mean().item() * 100

            mean_det_jac_scores.append(mean_det_jac)
            negative_jacobian_percents.append(negative_percent)

            # Apply the same predicted deformation to the moving mask.
            warped_mask = mask_transformer(moving_mask, flow)

            # Crop back to the original 100 x 76 image dimensions.
            warped_mask = warped_mask[
                0, 0, 14:114, 26:102
            ].cpu().numpy()

            warped_mask = np.rint(warped_mask).astype(np.uint8)

            original_mask = masks[i, 0]
            fixed_mask = masks[i, 1]

            pair_before = []
            pair_after = []

            pair_before_h = []
            pair_after_h = []

            # Evaluate anatomical labels 1-4, excluding background.
            for label in range(1, 5):
                before = dice_score(
                    original_mask, fixed_mask, label
                )
                after = dice_score(
                    warped_mask, fixed_mask, label
                )

                before_h = hausdorff_distance(
                    original_mask, fixed_mask, label
                )
                after_h = hausdorff_distance(
                    warped_mask, fixed_mask, label
                )

                if np.isfinite(before_h) and np.isfinite(after_h):
                    pair_before.append(before)
                    pair_after.append(after)

                if not np.isnan(before_h) and not np.isnan(after_h):
                    pair_before_h.append(before_h)
                    pair_after_h.append(after_h)

            before_scores.append(np.mean(pair_before))
            after_scores.append(np.mean(pair_after))

            before_hausdorff_scores.append(np.mean(pair_before_h))
            after_hausdorff_scores.append(np.mean(pair_after_h))

            np.savez_compressed(
                visualization_dir / f"registration_{i:02d}.npz",
                jacobian=det_jac.cpu().numpy(),
                moving_mask=original_mask,
                fixed_mask=fixed_mask,
                warped_mask=warped_mask
            )

            print(
                f"Pair {i+1:02d}: "
                f"Before Dice Scores={before_scores[-1]:.4f}, "
                f"After Dice Scores={after_scores[-1]:.4f}, "
                f"Before Hausdorff Distances={before_hausdorff_scores[-1]:.4f}, "
                f"After Hausdorff Distances={after_hausdorff_scores[-1]:.4f}"
            )

    before_scores = np.array(before_scores)
    after_scores = np.array(after_scores)

    before_hausdorff_scores = np.array(before_hausdorff_scores)
    after_hausdorff_scores = np.array(after_hausdorff_scores)

    mean_det_jac_scores = np.array(mean_det_jac_scores)
    negative_jacobian_percents = np.array(negative_jacobian_percents)

    print("\n FINAL RESULTS ")
    print(f"Number of test pairs: {len(images)}")
    print(f"Mean Dice before: {np.mean(before_scores):.4f}")
    print(f"Mean Dice after:  {np.mean(after_scores):.4f} (std {np.std(after_scores):.4f})")
    print(f"Mean Hausdorff before: {np.mean(before_hausdorff_scores):.4f}")
    print(f"Mean Hausdorff after: {np.mean(after_hausdorff_scores):.4f} (std {np.std(after_hausdorff_scores):.4f})")
    print(
        f"Mean improvement (Dice): "
        f"{np.mean(after_scores - before_scores):+.4f}"
    )
    print(
        f"Pairs improved (Dice): "
        f"{np.sum(after_scores > before_scores)}/{len(images)}"
    )
    print(
        f"Mean improvement (Hausdorff): "
        f"{np.mean(before_hausdorff_scores - after_hausdorff_scores):+.4f}"
    )
    print(
        f"Pairs improved (Hausdorff): "
        f"{np.sum(after_hausdorff_scores < before_hausdorff_scores)}/{len(images)}"
    )
    print(f"Mean DetJac: {np.mean(mean_det_jac_scores):.4f}")
    print(f"Mean negative Jacobian: {np.mean(negative_jacobian_percents):.2f}%")

    # Add one row per evaluated run to a shared results table.
    results_file = PROJECT_ROOT / "brain_mri" / "results.csv"
    write_header = not results_file.exists()
    settings = checkpoint.get("settings", {})

    with open(results_file, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                "run_name", "epoch", "loss", "lr", "smooth",
                "dice_before", "dice_after", "dice_after_std",
                "hd_before", "hd_after", "hd_after_std",
                "mean_detjac", "neg_jacobian_pct",
            ])
        writer.writerow([
            args.run_name, checkpoint.get("epoch", args.epoch),
            settings.get("loss", "mse"), settings.get("lr", 1e-4),
            settings.get("smooth", 0.1),
            f"{np.mean(before_scores):.4f}", f"{np.mean(after_scores):.4f}",
            f"{np.std(after_scores):.4f}",
            f"{np.mean(before_hausdorff_scores):.4f}",
            f"{np.mean(after_hausdorff_scores):.4f}",
            f"{np.std(after_hausdorff_scores):.4f}",
            f"{np.mean(mean_det_jac_scores):.4f}",
            f"{np.mean(negative_jacobian_percents):.2f}",
        ])
    print("Saved results to", results_file)


if __name__ == "__main__":
    main()
