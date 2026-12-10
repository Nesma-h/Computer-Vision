"""Run the model on a video file.

Example:  python scripts/process_video.py --video test.mp4
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from src import config
from src.fall_detector import FallDetector
from src.video_pipeline import process_video


def main():
    parser = argparse.ArgumentParser(description="Detect falls in a video")
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--model", default=config.DEFAULT_MODEL, choices=list(config.MODEL_PATHS))
    parser.add_argument("--no-smoothing", action="store_true")
    args = parser.parse_args()

    video_path = Path(args.video)
    output_path = Path(args.out) if args.out else config.OUTPUT_DIR / f"{video_path.stem}_annotated.mp4"

    summary = process_video(
        video_path,
        output_path,
        detector=FallDetector(args.model),
        smoothing=not args.no_smoothing,
    )
    print(f"Frames: {summary['frames']}")
    print(f"up: {summary['counts']['up']} | down: {summary['counts']['down']} | no person: {summary['counts']['no_person']}")
    print(f"Video: {summary['output_video']}")
    print(f"Labels: {summary['labels_csv']}")


if __name__ == "__main__":
    main()
