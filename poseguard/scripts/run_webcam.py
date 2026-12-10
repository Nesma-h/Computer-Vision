"""Live local webcam window, no Streamlit involved.

Example:  python scripts/run_webcam.py
Press ESC to quit.
"""
import argparse
import time

import cv2

import _bootstrap  # noqa: F401
from src.fall_detector import FallDetector, SmoothedDetector
from src.pose_extractor import PoseExtractor
from src.video_pipeline import annotate


def main():
    parser = argparse.ArgumentParser(description="Run the webcam with fall detection")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", default="KNN", choices=["KNN", "SVC", "LR", "GNB", "GBC"])
    parser.add_argument("--no-smoothing", action="store_true")
    parser.add_argument("--record", default=None, help="Optional path to save the video (avi)")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam. Try --camera 1")

    cap.set(3, 1280)
    cap.set(4, 720)
    width = int(cap.get(3))
    height = int(cap.get(4))

    writer = None
    if args.record:
        writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"MJPG"), 10, (width, height))

    extractor = PoseExtractor()
    detector = FallDetector(args.model)
    if not args.no_smoothing:
        detector = SmoothedDetector(detector)

    previous_time = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotated, landmarks = extractor.detect(frame, flip=True)
            if landmarks is not None:
                result = detector.predict(landmarks)
                annotate(annotated, result)

            current_time = time.time()
            fps = 1 / (current_time - previous_time) if previous_time else 0
            previous_time = current_time
            cv2.putText(annotated, f"FPS {fps:.0f}", (20, annotated.shape[0] - 20),
                        cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 0), 2)

            if writer is not None:
                writer.write(annotated)
            cv2.imshow("PoseGuard - fall detection (ESC to quit)", annotated)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        cap.release()
        extractor.close()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
