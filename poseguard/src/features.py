"""Feature helpers: landmarks -> the 33 y values the models were trained on."""
import numpy as np

from . import config


def y_vector(landmarks, height=config.FEATURE_HEIGHT):
    """The 33 y values in pixels, same as swap.append(cy) in dataset.ipynb."""
    return np.array([int(lm[1] * height) for lm in landmarks], dtype=np.int32)


def xy_points(landmarks, height=config.FEATURE_HEIGHT, width=1280):
    """Pixel coordinates (x, y) for every landmark, for drawing only."""
    return np.array([[int(lm[0] * width), int(lm[1] * height)] for lm in landmarks], dtype=np.int32)
