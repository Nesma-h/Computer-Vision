"""Run inference on one grayscale MRI image and save a visualization."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from src.model import build_model
from src.utils import get_device, load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", default="outputs/best_model.pth")
    parser.add_argument("--output", default="outputs/prediction.png")
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    device = get_device()
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})
    image_size = args.image_size or config.get("image_size", 256)
    model = build_model(config.get("encoder", "resnet34"), "none").to(device)
    load_checkpoint(args.checkpoint, model, device)
    model.eval()

    with Image.open(args.image) as source:
        original = source.convert("L")
    resized = original.resize((image_size, image_size), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32)
    low, high = float(array.min()), float(array.max())
    array = (array - low) / (high - low) if high > low else np.zeros_like(array)
    tensor = torch.from_numpy(array).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        probability = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()
    mask = (probability >= args.threshold).astype(np.uint8)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    axes[0].imshow(resized, cmap="gray")
    axes[0].set_title("MRI")
    axes[1].imshow(mask, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Predicted mask")
    axes[2].imshow(resized, cmap="gray")
    axes[2].imshow(mask, cmap="autumn", alpha=0.4)
    axes[2].set_title("Overlay")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved prediction to {output_path.resolve()}")


if __name__ == "__main__":
    main()
