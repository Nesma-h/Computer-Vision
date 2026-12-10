"""Project settings: paths and constants.

Same approach as the lab: 33 MediaPipe landmarks, the dataset is the 33 y
values per frame, and the classes are ['up', 'down'].
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

for _folder in (MODELS_DIR, DATA_DIR, OUTPUT_DIR):
    _folder.mkdir(parents=True, exist_ok=True)

# Same class order as the lab: classes = ['up', 'down']  (0 = up, 1 = down)
CLASSES = ["up", "down"]
CLASS_DISPLAY = {"up": "Up (standing)", "down": "Down (fall)"}

NUM_LANDMARKS = 33

# The dataset was recorded on a 1280x720 video and landmarks come out
# normalized (0..1), so we multiply by 720 to match the scale the model was
# trained on, whatever the size of the input frame.
FEATURE_HEIGHT = 720

MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

SMOOTHING_WINDOW = 7          # majority vote over the last few frames

SCALER_PATH = MODELS_DIR / "minmax.joblib"
MODEL_PATHS = {
    "KNN": MODELS_DIR / "KNC.joblib",
    "SVC": MODELS_DIR / "SVC.joblib",
    "LR": MODELS_DIR / "LR.joblib",
    "GNB": MODELS_DIR / "GNB.joblib",
    "GBC": MODELS_DIR / "GBC.joblib",
}
MODEL_NOTES = {
    "KNN": "K-Nearest Neighbours",
    "SVC": "Support Vector Classifier (RBF)",
    "LR": "Logistic Regression",
    "GNB": "Gaussian Naive Bayes",
    "GBC": "Gradient Boosting",
}
DEFAULT_MODEL = "KNN"
METRICS_PATH = MODELS_DIR / "metrics.json"
DATASET_PATH = DATA_DIR / "lab8_keypoints.csv"
