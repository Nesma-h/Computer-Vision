"""Evaluate a trained checkpoint on the held-out test split."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import BrainSegmentationDataset
from src.metrics import dice_score_from_logits, iou_score_from_logits
from src.model import build_model
from src.utils import get_device, load_checkpoint


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--checkpoint", default="outputs/best_model.pth")
    parser.add_argument("--output-dir", default="outputs/test")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    device = get_device()
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})
    encoder = config.get("encoder", "resnet34")
    model = build_model(encoder, "none").to(device)
    load_checkpoint(args.checkpoint, model, device)
    model.eval()

    dataset = BrainSegmentationDataset(
        Path(args.data_dir) / "test", args.image_size, augment=False
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)
    dice_values, iou_values = [], []
    output_dir = Path(args.output_dir)
    predictions_dir = output_dir / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    for images, masks, names in tqdm(loader, desc="Testing"):
        images, masks = images.to(device), masks.to(device)
        logits = model(images)
        probs = torch.sigmoid(logits)
        preds = (probs >= args.threshold).float()
        # Store per-image scores, rather than averaging batch averages.
        for i, name in enumerate(names):
            dice_values.append(dice_score_from_logits(
                logits[i:i+1], masks[i:i+1], args.threshold
            ))
            iou_values.append(iou_score_from_logits(
                logits[i:i+1], masks[i:i+1], args.threshold
            ))
            if len(list(predictions_dir.glob("*.png"))) < 20:
                fig, axes = plt.subplots(1, 4, figsize=(12, 3))
                axes[0].imshow(images[i, 0].cpu(), cmap="gray")
                axes[0].set_title("MRI")
                axes[1].imshow(masks[i, 0].cpu(), cmap="gray", vmin=0, vmax=1)
                axes[1].set_title("Ground truth")
                axes[2].imshow(preds[i, 0].cpu(), cmap="gray", vmin=0, vmax=1)
                axes[2].set_title("Prediction")
                axes[3].imshow(images[i, 0].cpu(), cmap="gray")
                axes[3].imshow(preds[i, 0].cpu(), cmap="autumn", alpha=0.4)
                axes[3].set_title("Overlay")
                for ax in axes:
                    ax.axis("off")
                fig.tight_layout()
                safe_name = Path(name).stem
                fig.savefig(predictions_dir / f"{safe_name}_result.png", dpi=120)
                plt.close(fig)

    if not dice_values:
        raise RuntimeError("Test set is empty.")
    results = {
        "test_samples": len(dice_values),
        "dice_coefficient": sum(dice_values) / len(dice_values),
        "iou": sum(iou_values) / len(iou_values),
        "threshold": args.threshold,
        "checkpoint": str(Path(args.checkpoint)),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "test_metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
