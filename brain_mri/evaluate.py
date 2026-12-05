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


def main():
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print("Using device:", device)

    data_dir = PROJECT_ROOT / "datasets" / "brain_mri"

    images = np.load(
        data_dir / "brain_test_image_for_registration.npy"
    )
    masks = np.load(
        data_dir / "brain_test_label_for_registration.npy"
    )

    config = get_2DTransMorph_config()
    config.img_size = (128, 128)

    model = TransMorph(config).to(device)

    checkpoint_path = (
        PROJECT_ROOT
        / "brain_mri"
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

    # Nearest-neighbor interpolation preserves segmentation labels.
    mask_transformer = SpatialTransformer(
        (128, 128), mode="nearest"
    ).to(device)

    before_scores = []
    after_scores = []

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

            # Evaluate anatomical labels 1–4, excluding background.
            for label in range(1, 5):
                before = dice_score(
                    original_mask, fixed_mask, label
                )
                after = dice_score(
                    warped_mask, fixed_mask, label
                )

                if not np.isnan(before) and not np.isnan(after):
                    pair_before.append(before)
                    pair_after.append(after)

            before_scores.append(np.mean(pair_before))
            after_scores.append(np.mean(pair_after))

            print(
                f"Pair {i+1:02d}: "
                f"Before={before_scores[-1]:.4f}, "
                f"After={after_scores[-1]:.4f}"
            )

    before_scores = np.array(before_scores)
    after_scores = np.array(after_scores)

    print("\n FINAL RESULTS ")
    print(f"Number of test pairs: {len(images)}")
    print(f"Mean Dice before: {np.mean(before_scores):.4f}")
    print(f"Mean Dice after:  {np.mean(after_scores):.4f}")
    print(
        f"Mean improvement: "
        f"{np.mean(after_scores - before_scores):+.4f}"
    )
    print(
        f"Pairs improved: "
        f"{np.sum(after_scores > before_scores)}/{len(images)}"
    )


if __name__ == "__main__":
    main()