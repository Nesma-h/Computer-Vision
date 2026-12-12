from datasets import load_dataset
from pathlib import Path
from tqdm import tqdm

print("Loading JCBTD dataset...")

dataset = load_dataset(
    "chehablab/JCBTD",
    split="train"
)

images_dir = Path("data/raw/images")
masks_dir = Path("data/raw/masks")

images_dir.mkdir(parents=True, exist_ok=True)
masks_dir.mkdir(parents=True, exist_ok=True)

print(f"Total samples: {len(dataset)}")

for i, sample in enumerate(tqdm(dataset)):
    image = sample["image"]
    mask = sample["mask"]

    image.save(images_dir / f"{i:04d}.png")
    mask.save(masks_dir / f"{i:04d}.png")

print("Dataset downloaded and extracted successfully!")