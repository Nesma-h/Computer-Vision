"""The decision layer: the trained classifier, nothing else.

Same as the last cell of the lab:
landmarks -> 33 y -> MinMaxScaler -> model.predict -> up / down

There is no rule, threshold, distance or angle fallback anywhere in here: if the
models are not trained yet, the app tells the user to train them instead of
guessing.
"""
from collections import Counter, deque

import numpy as np

from . import config
from .features import y_vector


class ModelNotTrained(RuntimeError):
    """Raised when the scaler or a model file is missing from models/."""


class FallDetector:
    """Loads minmax + one trained model from models/ and predicts per frame."""

    def __init__(self, model_name=config.DEFAULT_MODEL):
        self.model_name = model_name
        self.scaler = None
        self.model = None
        self.loaded = False
        self.load_error = None
        self._load()

    def _load(self):
        model_path = config.MODEL_PATHS.get(self.model_name)
        if not config.SCALER_PATH.exists() or model_path is None or not model_path.exists():
            return
        from joblib import load

        try:
            self.scaler = load(config.SCALER_PATH)
            self.model = load(model_path)
            self.loaded = True
        except Exception as error:  # noqa: BLE001
            # Saved with a different scikit-learn version: report it, never guess.
            self.load_error = f"{type(error).__name__}: {error}"
            self.scaler = None
            self.model = None
            self.loaded = False

    def _require_model(self):
        if not self.loaded:
            message = (
                f"No trained model found for {self.model_name} in {config.MODELS_DIR}. "
                "Train the models first (python scripts/train.py, or the Train tab in the app)."
            )
            if self.load_error:
                message += f" Loading failed with: {self.load_error}"
            raise ModelNotTrained(message)

    def predict(self, landmarks):
        """Return the classifier label, its confidence and the class probabilities."""
        self._require_model()

        features = y_vector(landmarks).reshape(1, -1)
        scaled = self.scaler.transform(features)
        index = int(self.model.predict(scaled)[0])
        label = config.CLASSES[index] if 0 <= index < len(config.CLASSES) else str(index)

        probabilities = {}
        confidence = None
        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(scaled)[0]
            classes = getattr(self.model, "classes_", list(range(len(proba))))
            probabilities = {
                config.CLASSES[int(cls)] if int(cls) < len(config.CLASSES) else str(cls): float(prob)
                for cls, prob in zip(classes, proba)
            }
            confidence = float(np.max(proba))

        return {
            "label": label,
            "confidence": confidence,
            "probabilities": probabilities,
            "source": f"model:{self.model_name}",
        }


class SmoothedDetector:
    """Majority vote over the last N frames so the label stops flickering."""

    def __init__(self, detector, window=config.SMOOTHING_WINDOW):
        self.detector = detector
        self.history = deque(maxlen=window)

    def predict(self, landmarks):
        result = self.detector.predict(landmarks)
        self.history.append(result["label"])
        if len(self.history) >= 3:
            most_common = Counter(self.history).most_common(1)[0][0]
            result["raw_label"] = result["label"]
            result["label"] = most_common
        return result

    def reset(self):
        self.history.clear()
