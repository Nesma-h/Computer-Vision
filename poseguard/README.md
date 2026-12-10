# PoseGuard - Real-Time Fall Detection

PoseGuard watches a person through a webcam, a video or a single photo and labels
the pose as **up** (standing) or **down** (fallen). Every frame goes through
MediaPipe Pose, becomes a 33-value feature vector, is normalised with a
MinMaxScaler and is classified by a trained scikit-learn model.

The decision comes from the model only. There is no hand-written rule, no
threshold, no distance check and no angle calculation anywhere in the
classification path.

---

## How it works

```
frame
  -> MediaPipe Pose          33 body landmarks (nose ... ankles)
  -> feature vector          the 33 y values, multiplied by 720
  -> MinMaxScaler            the scaler fitted during training
  -> trained classifier      KNN / SVC / LR / GNB / GBC
  -> up or down + class probabilities
```

- Only the y coordinate of each landmark is used, the same feature set the models
  were trained on: 33 numbers per frame, one frame per row.
- Landmarks are normalised to the image, so the video resolution does not matter;
  multiplying by 720 keeps the scale of the training data.
- Optional smoothing takes a majority vote over the last 7 model predictions so
  the label does not flicker between frames.
- If no trained model is present the app does not guess: it trains on first
  launch, or asks you to run the training script.

## Models compared

Five classifiers are trained on the same scaled features with an 85 / 15
train/test split (`random_state=11`). Measured on the shipped dataset
(4,986 frames):

| Model | Test accuracy | F1 (down) |
| --- | --- | --- |
| Gradient Boosting (GBC) | 0.9987 | 0.9986 |
| Support Vector Classifier, RBF (SVC) | 0.9973 | 0.9972 |
| K-Nearest Neighbours (KNN) | 0.9960 | 0.9958 |
| Logistic Regression (LR) | 0.9920 | 0.9915 |
| Gaussian Naive Bayes (GNB) | 0.9920 | 0.9915 |

The numbers come from the data in `data/lab8_keypoints.csv`; retraining can move
them slightly because of the scikit-learn version. `python scripts\train.py`
prints the same table and writes `models/metrics.json`.

## What the app does

- **Image** - upload a photo, see the MediaPipe skeleton, the classifier label,
  the confidence and the class probabilities. The 33 landmarks can be shown as a
  table.
- **Video** - process a whole clip, see three sampled result frames, download the
  annotated video and a CSV with the label of every frame, plus the fall ratio.
- **Camera** - two modes:
  - **Live (real time)**: the webcam is read on the same machine, every frame is
    classified, and the annotated stream shows the running label, confidence and
    FPS. The session can be downloaded as an mp4.
  - **Snapshot**: a single frame through the browser camera.
- **Train** - dataset counts, a training button, train/test accuracy, F1 for the
  down class and the confusion matrix of every model.
- **How it works** - the pipeline in six steps.

The sidebar selects the classifier, smoothing, mirroring and the landmark table.

## Run it on Windows

1. Install **Python 3.11** from python.org and tick **Add python.exe to PATH**.
2. Unzip the folder and open **RUN_WINDOWS.txt**; it has the exact commands.
3. In Command Prompt, inside the project folder:

```bat
py -3 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts\train.py
streamlit run app.py
```

PoseGuard opens on `http://localhost:8501`. Training first is required: the
project ships without model files, and the decision always comes from a trained
model.

## Project structure

```
poseguard/
├── app.py                     Streamlit app: tabs, camera loop, training UI
├── .streamlit/config.toml     dark theme colours
├── RUN_WINDOWS.txt            exact Windows commands
├── requirements.txt
├── data/
│   └── lab8_keypoints.csv     dataset: 33 y values + label (0 = up, 1 = down)
├── models/                    created by training (minmax + 5 models + metrics)
├── outputs/                   annotated videos, per-frame CSVs, live sessions
├── src/
│   ├── config.py              paths and constants
│   ├── pose_extractor.py      33 MediaPipe landmarks (solutions or Tasks API)
│   ├── features.py            the 33 y feature vector
│   ├── dataset_builder.py     build a dataset from a video or the webcam
│   ├── train_model.py         the five models, MinMaxScaler, joblib output
│   ├── fall_detector.py       the ML decision layer plus frame smoothing
│   ├── video_pipeline.py      annotate and run an image, a video or one frame
│   ├── ui.py                  theme CSS and the HTML components
│   └── yolo_pose.py           optional YOLOv8/v9 pose variant
└── scripts/
    ├── train.py
    ├── process_video.py
    ├── run_webcam.py
    ├── collect_dataset.py
    └── merge_dataset.py
```

## Dataset

`data/lab8_keypoints.csv` holds about 5,000 frames: 33 y values plus the label
(`0` = up, `1` = down). You can add your own frames and retrain:

```bat
python scripts\collect_dataset.py --source webcam --label up --out data\up_mine.csv --seconds 20
python scripts\collect_dataset.py --source video --label down --video falls.mp4 --out data\down_mine.csv
python scripts\merge_dataset.py --up data\up_mine.csv --down data\down_mine.csv
python scripts\train.py
```

## Limits

- One person per frame; the whole body should be visible.
- The models were trained on frames from recorded videos. A new room, camera
  angle or lighting can shift the result, so retraining on your own frames is the
  honest fix.
- Only 2D landmark coordinates are used, so the model cannot tell a fall from
  lying down on purpose.
- PoseGuard is a course project and a portfolio piece, not a certified medical or
  safety device.

## Attribution

PoseGuard follows the Lab 8 "Falling Person (Pose Estimation)" exercise from the
course: MediaPipe Pose landmarks, the 33 y feature vector and the same five
classifiers (Logistic Regression, SVC, Gradient Boosting, Gaussian Naive Bayes,
KNN), rebuilt as a packaged application with a live camera mode.
