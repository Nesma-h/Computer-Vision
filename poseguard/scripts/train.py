"""Train the models from a CSV file.

Example:  python scripts/train.py --data data/lab8_keypoints.csv
"""
import argparse

import _bootstrap  # noqa: F401
from src import config
from src.train_model import print_summary, train


def main():
    parser = argparse.ArgumentParser(description="Train the falling-person models")
    parser.add_argument("--data", default=str(config.DATASET_PATH))
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--random-state", type=int, default=11)
    args = parser.parse_args()

    print(f"Dataset: {args.data}")
    results = train(csv_path=args.data, test_size=args.test_size, random_state=args.random_state)
    print_summary(results)
    print(f"\nSaved to: {config.MODELS_DIR}")


if __name__ == "__main__":
    main()
