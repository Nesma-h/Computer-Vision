import random
import shutil
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import GroupShuffleSplit

RAW_IMAGES = Path("data/raw/images")
RAW_MASKS = Path("data/raw/masks")
OUTPUT = Path("data/processed")

def main():
    print("Loading dataset metadata...")

    dataset = load_dataset("chehablab/JCBTD", split="train")

    if "patient_id" not in dataset.column_names:
        raise ValueError("patient_id is missing from the dataset!")

    images = sorted(RAW_IMAGES.glob("*.png"))
    masks = sorted(RAW_MASKS.glob("*.png"))

    if len(images) != len(dataset) or len(masks) != len(dataset):
        raise ValueError("Image/mask count does not match dataset metadata!")

    df = pd.DataFrame({
        "filename": [f"{i:04d}.png" for i in range(len(dataset))],
        "patient_id": dataset["patient_id"],
    })

    # Split test patients first
    splitter1 = GroupShuffleSplit(
        n_splits=1, test_size=0.15, random_state=42
    )
    train_val_idx, test_idx = next(
        splitter1.split(df, groups=df["patient_id"])
    )

    train_val = df.iloc[train_val_idx].reset_index(drop=True)
    test = df.iloc[test_idx].reset_index(drop=True)

    # Split remaining patients into train and validation
    splitter2 = GroupShuffleSplit(
        n_splits=1, test_size=0.17647, random_state=42
    )
    train_idx, val_idx = next(
        splitter2.split(train_val, groups=train_val["patient_id"])
    )

    splits = {
        "train": train_val.iloc[train_idx],
        "val": train_val.iloc[val_idx],
        "test": test,
    }

    # Verify no patient appears in more than one split
    train_ids = set(splits["train"]["patient_id"])
    val_ids = set(splits["val"]["patient_id"])
    test_ids = set(splits["test"]["patient_id"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    # Remove old splits to avoid mixing old and new files
    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)

    for split_name, split_df in splits.items():
        images_out = OUTPUT / split_name / "images"
        masks_out = OUTPUT / split_name / "masks"

        images_out.mkdir(parents=True, exist_ok=True)
        masks_out.mkdir(parents=True, exist_ok=True)

        for filename in split_df["filename"]:
            shutil.copy2(RAW_IMAGES / filename, images_out / filename)
            shutil.copy2(RAW_MASKS / filename, masks_out / filename)

    print("\nPatient-level split completed successfully!")

    for split_name, split_df in splits.items():
        print(
            f"{split_name}: {len(split_df)} images | "
            f"{split_df['patient_id'].nunique()} patients"
        )

    print("\nNo patient overlap between train, validation, and test.")
    print(f"Output: {OUTPUT.resolve()}")


if __name__ == "__main__":
    main()