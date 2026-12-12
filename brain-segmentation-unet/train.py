"""Train a fine-tuned U-Net for binary brain MRI segmentation."""
import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import BrainSegmentationDataset
from src.losses import DiceBCELoss
from src.metrics import dice_score_from_logits
from src.model import build_model
from src.utils import get_device, save_checkpoint, set_seed


def run_epoch(model, loader, criterion, optimizer, device, training):
    model.train(training)
    total_loss, total_dice, batches = 0.0, 0.0, 0
    context = torch.enable_grad if training else torch.no_grad
    with context():
        for images, masks, _ in tqdm(loader, leave=False):
            images, masks = images.to(device), masks.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, masks)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item()
            total_dice += dice_score_from_logits(logits.detach(), masks)
            batches += 1
    if batches == 0:
        raise RuntimeError("DataLoader is empty. Check the dataset folders.")
    return total_loss / batches, total_dice / batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--encoder", default="resnet34")
    parser.add_argument("--encoder-weights", choices=["imagenet", "none"], default="imagenet")
    parser.add_argument("--freeze-encoder-epochs", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.image_size < 32:
        parser.error("epochs/batch-size must be positive and image-size must be >= 32.")
    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    data_dir = Path(args.data_dir)
    train_ds = BrainSegmentationDataset(data_dir / "train", args.image_size, augment=True)
    val_ds = BrainSegmentationDataset(data_dir / "val", args.image_size, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=device.type == "cuda")

    model = build_model(args.encoder, args.encoder_weights).to(device)
    criterion = DiceBCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    history_path = output_dir / "history.csv"
    best_dice = -1.0
    patience, epochs_without_improvement = 7, 0
    config = vars(args).copy()

    with history_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=[
            "epoch", "train_loss", "train_dice", "val_loss", "val_dice", "learning_rate"
        ])
        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            if epoch == args.freeze_encoder_epochs + 1 and args.freeze_encoder_epochs > 0:
                if hasattr(model, "unfreeze_encoder"):
                    model.unfreeze_encoder()
                    print("Encoder unfrozen: fine-tuning the full network.")
            elif epoch == 1 and args.freeze_encoder_epochs > 0:
                if hasattr(model, "freeze_encoder"):
                    model.freeze_encoder()
                    print(f"Encoder frozen for the first {args.freeze_encoder_epochs} epoch(s).")

            train_loss, train_dice = run_epoch(
                model, train_loader, criterion, optimizer, device, training=True
            )
            val_loss, val_dice = run_epoch(
                model, val_loader, criterion, None, device, training=False
            )
            scheduler.step(val_dice)
            lr = optimizer.param_groups[0]["lr"]
            row = {
                "epoch": epoch, "train_loss": train_loss, "train_dice": train_dice,
                "val_loss": val_loss, "val_dice": val_dice, "learning_rate": lr
            }
            writer.writerow(row)
            csv_file.flush()
            print(
                f"Epoch {epoch:03d}/{args.epochs} | "
                f"train loss {train_loss:.4f}, dice {train_dice:.4f} | "
                f"val loss {val_loss:.4f}, dice {val_dice:.4f} | lr {lr:.2e}"
            )

            if val_dice > best_dice:
                best_dice = val_dice
                epochs_without_improvement = 0
                save_checkpoint(output_dir / "best_model.pth", model, epoch, best_dice, config)
                print(f"Saved best checkpoint (validation Dice={best_dice:.4f}).")
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    print(f"Early stopping: validation Dice did not improve for {patience} epochs.")
                    break

    print(f"Training complete. Best validation Dice: {best_dice:.4f}")
    print(f"Checkpoint: {(output_dir / 'best_model.pth').resolve()}")


if __name__ == "__main__":
    main()
