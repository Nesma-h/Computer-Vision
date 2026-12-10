"""Training, following the lab notebook step by step.

MinMaxScaler -> train_test_split(0.15, random_state=11) ->
LogisticRegression / SVC / GradientBoosting / GaussianNB / KNN ->
joblib (minmax.joblib + KNC.joblib + SVC.joblib ...)
"""
import json

import pandas as pd
from joblib import dump
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

from . import config


def load_dataset(csv_path=config.DATASET_PATH):
    data = pd.read_csv(csv_path)
    if "label" not in data.columns:
        raise ValueError("The dataset needs a column named 'label'.")
    X = data.drop(columns=["label"]).to_numpy(dtype=float)
    y = data["label"].to_numpy()
    return X, y, data


def build_models():
    """The same five models as the notebook."""
    return {
        "LR": LogisticRegression(max_iter=1000, solver="liblinear"),
        "SVC": SVC(kernel="rbf", max_iter=300, probability=True, random_state=11),
        "GBC": GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=33),
        "GNB": GaussianNB(),
        "KNN": KNeighborsClassifier(),
    }


def train(csv_path=config.DATASET_PATH, test_size=0.15, random_state=11, save=True):
    X, y, data = load_dataset(csv_path)

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, shuffle=True, random_state=random_state
    )

    results = {}
    for name, model in build_models().items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        results[name] = {
            "train_accuracy": round(float(model.score(X_train, y_train)), 4),
            "test_accuracy": round(float(model.score(X_test, y_test)), 4),
            "f1_down": round(float(f1_score(y_test, predictions, pos_label=1)), 4),
            "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
            "report": classification_report(
                y_test, predictions, labels=[0, 1], target_names=config.CLASSES,
                output_dict=True, zero_division=0,
            ),
        }
        if save:
            dump(model, config.MODEL_PATHS[name])

    if save:
        dump(scaler, config.SCALER_PATH)
        metrics = {
            "dataset": str(csv_path),
            "rows": int(len(y)),
            "up_frames": int((y == 0).sum()),
            "down_frames": int((y == 1).sum()),
            "test_size": test_size,
            "random_state": random_state,
            "models": results,
        }
        config.METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return results


def print_summary(results):
    header = f"{'model':<6}{'train':>8}{'test':>8}{'f1(down)':>11}"
    print(header)
    print("-" * len(header))
    for name, scores in sorted(results.items(), key=lambda item: -item[1]["test_accuracy"]):
        print(f"{name:<6}{scores['train_accuracy']:>8.4f}{scores['test_accuracy']:>8.4f}{scores['f1_down']:>11.4f}")
