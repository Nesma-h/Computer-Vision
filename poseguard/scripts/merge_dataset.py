"""Merge the up and down CSVs and shuffle them, the last step of dataset.ipynb."""
import argparse

import _bootstrap  # noqa: F401
from src import config
from src.dataset_builder import merge_and_shuffle


def main():
    parser = argparse.ArgumentParser(description="Merge and shuffle the dataset")
    parser.add_argument("--up", required=True)
    parser.add_argument("--down", required=True)
    parser.add_argument("--out", default=str(config.DATASET_PATH))
    args = parser.parse_args()

    data = merge_and_shuffle(args.up, args.down, args.out)
    print(f"Saved {len(data)} rows to {args.out}")


if __name__ == "__main__":
    main()
