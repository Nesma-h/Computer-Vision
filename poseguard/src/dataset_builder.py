"""Build the dataset: video or webcam -> CSV with 33 y values + label."""
import cv2
import pandas as pd

from . import config
from .features import y_vector
from .pose_extractor import PoseExtractor


def _columns():
    return [f"y{i}" for i in range(config.NUM_LANDMARKS)] + ["label"]


def extract_from_video(video_path, label, flip=True, max_frames=None):
    """Keep every frame that has a person in it, with its 33 y values and the label."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open the video: {video_path}")

    extractor = PoseExtractor()
    rows = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            _, landmarks = extractor.detect(frame, flip=flip, draw=False)
            if landmarks is not None:
                rows.append(list(y_vector(landmarks)) + [int(label)])
            if max_frames is not None and len(rows) >= max_frames:
                break
    finally:
        cap.release()
        extractor.close()

    return pd.DataFrame(rows, columns=_columns())


def extract_from_webcam(label, camera_index=0, seconds=15, flip=True):
    """Record from a local webcam for a fixed time (press ESC to stop early)."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise ValueError("Could not open the webcam. Try another camera index (0 or 1).")

    extractor = PoseExtractor()
    rows = []
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    max_frames = int(fps * seconds)
    try:
        while len(rows) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            annotated, landmarks = extractor.detect(frame, flip=flip)
            if landmarks is not None:
                rows.append(list(y_vector(landmarks)) + [int(label)])
            cv2.putText(annotated, f"recording: {len(rows)}", (20, 40),
                        cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)
            cv2.imshow("collect dataset (ESC to stop)", annotated)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        cap.release()
        extractor.close()
        cv2.destroyAllWindows()

    return pd.DataFrame(rows, columns=_columns())


def merge_and_shuffle(up_csv, down_csv, out_csv):
    """concat + shuffle, the last step of dataset.ipynb."""
    up = pd.read_csv(up_csv)
    down = pd.read_csv(down_csv)
    data = pd.concat([up, down]).sample(frac=1, random_state=11).reset_index(drop=True)
    data.to_csv(out_csv, index=False)
    return data
