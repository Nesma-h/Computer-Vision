"""Paired 2D image/mask dataset."""
from pathlib import Path
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _load_grayscale(path):
    with Image.open(path) as image:
        return image.convert("L")


class BrainSegmentationDataset(Dataset):
    def __init__(self, split_dir, image_size=256, augment=False):
        self.split_dir = Path(split_dir)
        self.images_dir = self.split_dir / "images"
        self.masks_dir = self.split_dir / "masks"
        if not self.images_dir.is_dir() or not self.masks_dir.is_dir():
            raise FileNotFoundError(
                f"Expected {self.images_dir} and {self.masks_dir}. "
                "Run prepare_data.py first and check the README."
            )

        image_paths = sorted(
            p for p in self.images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        mask_map = {
            p.stem: p for p in self.masks_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        }
        self.pairs = [(p, mask_map[p.stem]) for p in image_paths if p.stem in mask_map]
        missing = [p.name for p in image_paths if p.stem not in mask_map]
        if missing:
            raise ValueError(f"Masks missing for {len(missing)} image(s), e.g. {missing[:5]}")
        if not self.pairs:
            raise ValueError(f"No paired images found in {self.images_dir} and {self.masks_dir}")
        self.image_size = int(image_size)
        self.augment = augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]
        image = _load_grayscale(image_path).resize(
            (self.image_size, self.image_size), Image.Resampling.BILINEAR
        )
        mask = _load_grayscale(mask_path).resize(
            (self.image_size, self.image_size), Image.Resampling.NEAREST
        )

        image = np.asarray(image, dtype=np.float32)
        mask = np.asarray(mask, dtype=np.float32)

        # Per-slice min-max normalization; safe for constant-valued images.
        image_min, image_max = float(image.min()), float(image.max())
        if image_max > image_min:
            image = (image - image_min) / (image_max - image_min)
        else:
            image = np.zeros_like(image, dtype=np.float32)

        # Any non-zero mask value is foreground.
        mask = (mask > 0).astype(np.float32)

        if self.augment:
            if random.random() < 0.5:
                image, mask = np.fliplr(image).copy(), np.fliplr(mask).copy()
            if random.random() < 0.5:
                image, mask = np.flipud(image).copy(), np.flipud(mask).copy()
            # Right-angle rotations preserve mask labels and avoid interpolation artifacts.
            k = random.randint(0, 3)
            if k:
                image, mask = np.rot90(image, k).copy(), np.rot90(mask, k).copy()

        image_tensor = torch.from_numpy(image).unsqueeze(0).float()
        mask_tensor = torch.from_numpy(mask).unsqueeze(0).float()
        return image_tensor, mask_tensor, image_path.name
