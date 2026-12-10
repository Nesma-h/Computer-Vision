"""Extract the 33 MediaPipe Pose landmarks from a frame.

Works with both MediaPipe generations:
- mediapipe 0.10.x -> mp.solutions.pose (what the lab videos use)
- mediapipe 1.x    -> Tasks API (PoseLandmarker), because solutions was removed
"""
import urllib.request

import cv2
import mediapipe as mp
import numpy as np

from . import config

# Official 33-landmark skeleton connections (we draw them ourselves on the Tasks API).
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
]

TASK_MODELS = {
    0: ("pose_landmarker_lite.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"),
    1: ("pose_landmarker_full.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"),
    2: ("pose_landmarker_heavy.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"),
}


def has_legacy_solutions():
    return hasattr(mp, "solutions") and hasattr(mp.solutions, "pose")


def _task_model_path(model_complexity=1):
    name, url = TASK_MODELS.get(int(model_complexity), TASK_MODELS[1])
    path = config.MODELS_DIR / name
    if not path.exists():
        print(f"Downloading the MediaPipe pose model once: {name} ...")
        try:
            urllib.request.urlretrieve(url, path)
        except Exception as error:  # noqa: BLE001
            raise RuntimeError(
                f"Could not download the MediaPipe model ({url}). "
                f"Download it manually and place it at {path}"
            ) from error
    return path


def draw_skeleton(frame, landmarks, color=(0, 200, 0)):
    """Draw the skeleton from normalized landmarks."""
    height, width = frame.shape[:2]
    points = [(int(lm[0] * width), int(lm[1] * height)) for lm in landmarks]
    for start, end in POSE_CONNECTIONS:
        cv2.line(frame, points[start], points[end], color, 2)
    for point in points:
        cv2.circle(frame, point, 4, (0, 0, 255), -1)


class PoseExtractor:
    """One interface for pulling the 33 landmarks out of an image or a video frame."""

    def __init__(self, static_image_mode=False, model_complexity=1):
        self.static_image_mode = static_image_mode
        self.model_complexity = model_complexity
        self.legacy = has_legacy_solutions()
        self._timestamp_ms = 0
        self._landmarker = None
        self._pose = None

        if self.legacy:
            self._mp_pose = mp.solutions.pose
            self._mp_drawing = mp.solutions.drawing_utils
            self._pose = self._mp_pose.Pose(
                static_image_mode=static_image_mode,
                model_complexity=model_complexity,
                min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
                min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
            )
        else:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            mode = vision.RunningMode.IMAGE if static_image_mode else vision.RunningMode.VIDEO
            options = vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(_task_model_path(model_complexity))),
                running_mode=mode,
                num_poses=1,
                min_pose_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
                min_pose_presence_confidence=config.MIN_DETECTION_CONFIDENCE,
                min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
            )
            self._landmarker = vision.PoseLandmarker.create_from_options(options)

    def detect(self, frame_bgr, flip=True, draw=True, timestamp_ms=None):
        """Return (annotated frame, landmarks).

        landmarks is an np.array shaped (33, 4): x, y, z, visibility (all 0..1),
        or None when no person was found.
        """
        image = cv2.flip(frame_bgr, 1) if flip else frame_bgr.copy()
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.legacy:
            rgb.flags.writeable = False
            results = self._pose.process(rgb)
            rgb.flags.writeable = True
            landmarks = None
            if results.pose_landmarks:
                points = [[lm.x, lm.y, lm.z, lm.visibility] for lm in results.pose_landmarks.landmark]
                if len(points) == config.NUM_LANDMARKS:
                    landmarks = np.array(points, dtype=np.float32)
                if draw:
                    self._mp_drawing.draw_landmarks(
                        image, results.pose_landmarks, self._mp_pose.POSE_CONNECTIONS
                    )
            return image, landmarks

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        if self.static_image_mode:
            result = self._landmarker.detect(mp_image)
        else:
            if timestamp_ms is None:
                self._timestamp_ms += 33
            else:
                self._timestamp_ms = max(int(timestamp_ms), self._timestamp_ms + 1)
            result = self._landmarker.detect_for_video(mp_image, self._timestamp_ms)

        landmarks = None
        if result.pose_landmarks:
            points = [[lm.x, lm.y, lm.z, getattr(lm, "visibility", 1.0)] for lm in result.pose_landmarks[0]]
            if len(points) == config.NUM_LANDMARKS:
                landmarks = np.array(points, dtype=np.float32)
        if draw and landmarks is not None:
            draw_skeleton(image, landmarks)
        return image, landmarks

    def close(self):
        if self.legacy and self._pose is not None:
            self._pose.close()
        if self._landmarker is not None:
            self._landmarker.close()
