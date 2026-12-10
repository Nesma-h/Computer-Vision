"""Collect new data (the dataset.ipynb workflow).

Examples:
  python scripts/collect_dataset.py --source webcam --label up  --out data/up_mine.csv --seconds 20
  python scripts/collect_dataset.py --source video  --label down --video falls.mp4 --out data/down_mine.csv
Then:
  python scripts/merge_dataset.py --up data/up_mine.csv --down data/down_mine.csv
"""
import argparse

import _bootstrap  # noqa: F401
from src.dataset_builder import extract_from_video, extract_from_webcam


def main():
    parser = argparse.ArgumentParser(description="Collect the 33 y values with a label")
    parser.add_argument("--source", choices=["webcam", "video"], required=True)
    parser.add_argument("--label", choices=["up", "down"], required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--video", default=None)
    parser.add_argument("--seconds", type=float, default=15)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    label_value = 0 if args.label == "up" else 1

    if args.source == "webcam":
        data = extract_from_webcam(label_value, camera_index=args.camera, seconds=args.seconds)
    else:
        if not args.video:
            raise SystemExit("--video is required with --source video")
        data = extract_from_video(args.video, label_value)

    data.to_csv(args.out, index=False)
    print(f"Saved {len(data)} rows to {args.out}")


if __name__ == "__main__":
    main()
