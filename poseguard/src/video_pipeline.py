"""Run the trained classifier on an image, a video frame or a live camera frame."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import config
from .fall_detector import FallDetector, SmoothedDetector
from .pose_extractor import PoseExtractor

COLORS = {"up": (0, 200, 0), "down": (0, 0, 255)}


def annotate(frame, result):
    """Write the classifier label on the frame (OpenCV cannot draw Arabic, so English only).

    The band and the text scale with the frame width so the label looks the same on a
    360 px preview and on a 1080p video.
    """
    height, width = frame.shape[:2]
    label = str(result.get("label", "?")).upper()
    color = COLORS.get(result.get("label"), (255, 255, 255))
    scale = max(0.55, min(1.5, width / 900))
    band = int(46 * scale) + 10
    cv2.rectangle(frame, (0, 0), (width, band), (0, 0, 0), -1)

    text = label
    confidence = result.get("confidence")
    if confidence is not None:
        text += f"  {confidence * 100:.0f}%"
    cv2.putText(
        frame,
        text,
        (int(14 * scale) + 4, int(band * 0.74)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95 * scale,
        color,
        max(1, int(2.4 * scale)),
        cv2.LINE_AA,
    )
    return frame


def detect_frame(frame_bgr, detector, extractor=None, flip=True):
    """One BGR frame -> (annotated frame, result dict)."""
    own_extractor = extractor is None
    extractor = extractor or PoseExtractor(static_image_mode=True)
    try:
        annotated, landmarks = extractor.detect(frame_bgr, flip=flip)
    finally:
        if own_extractor:
            extractor.close()

    if landmarks is None:
        return annotated, {"label": None, "landmarks_found": False, "probabilities": {}}

    result = detector.predict(landmarks)
    result["landmarks_found"] = True
    annotate(annotated, result)
    return annotated, result


def detect_image(frame_bgr, detector=None, flip=True):
    """One still image -> (annotated image, result dict)."""
    detector = detector or FallDetector()
    return detect_frame(frame_bgr, detector, flip=flip)


def process_video(video_path, output_path, detector=None, flip=True,
                  smoothing=True, progress_cb=None, write_labels=True):
    """Whole video -> annotated video plus a per-frame label CSV."""
    video_path = Path(video_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open the video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    extractor = PoseExtractor()
    base_detector = detector or FallDetector()
    active_detector = SmoothedDetector(base_detector) if smoothing else base_detector

    counts = {"up": 0, "down": 0, "no_person": 0}
    rows = []
    index = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotated, landmarks = extractor.detect(frame, flip=flip)
            label = None
            if landmarks is None:
                counts["no_person"] += 1
            else:
                result = active_detector.predict(landmarks)
                label = result["label"]
                counts[label] = counts.get(label, 0) + 1
                annotate(annotated, result)
            rows.append({"frame": index, "label": label})
            writer.write(annotated)
            index += 1
            if progress_cb and total:
                progress_cb(min(index / total, 1.0))
    finally:
        cap.release()
        writer.release()
        extractor.close()

    labels_csv = output_path.with_name(output_path.stem + "_labels.csv")
    if write_labels:
        pd.DataFrame(rows).to_csv(labels_csv, index=False)

    detected = counts["up"] + counts["down"]
    summary = {
        "frames": index,
        "fps": round(fps, 2),
        "size": [width, height],
        "counts": counts,
        "down_ratio": round(counts["down"] / detected, 3) if detected else 0.0,
        "output_video": str(output_path),
        "labels_csv": str(labels_csv) if write_labels else None,
        "model": getattr(base_detector, "model_name", "model"),
    }
    return summary


def sample_frames(video_path, count=3):
    """Grab a few frames from a finished video so the UI can show the result without a player."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if total <= 0:
        cap.release()
        return []
    picks = [int(total * (index + 0.5) / count) for index in range(count)]
    frames = []
    for position, frame_index in enumerate(picks):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if ok:
            frames.append((frame_index, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()
    return frames


def read_image(uploaded_file):
    """Read an uploaded image or a camera snapshot into a BGR array."""
    data = np.frombuffer(uploaded_file.read(), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)
