"""PoseGuard - real-time fall detection from pose landmarks.

Run with:  streamlit run app.py

The decision always comes from a trained classifier on the 33 pose landmarks.
There are no hand-written rules, thresholds, distances or angles anywhere in the
decision path.
"""
import sys
import time
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src import config
from src.fall_detector import FallDetector, ModelNotTrained, SmoothedDetector
from src.pose_extractor import PoseExtractor
from src.train_model import train
from src.ui import (callout, data_table, empty_state, flow, hero, inject_css, pill,
                    result_card, section, side_brand, side_title, stats)
from src.video_pipeline import (annotate, detect_image, process_video, read_image,
                                sample_frames)

st.set_page_config(
    page_title="PoseGuard - Real-Time Fall Detection",
    page_icon="🕺",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def models_ready():
    return config.SCALER_PATH.exists() and all(path.exists() for path in config.MODEL_PATHS.values())


@st.cache_resource(show_spinner=False)
def ensure_models():
    """Train the five models once on first run if models/ is empty."""
    if models_ready():
        return True, None
    try:
        train()
        return True, None
    except Exception as error:  # noqa: BLE001
        return False, f"{type(error).__name__}: {error}"


@st.cache_data(show_spinner=False)
def dataset_stats():
    if not config.DATASET_PATH.exists():
        return None
    data = pd.read_csv(config.DATASET_PATH)
    return {
        "rows": int(len(data)),
        "up": int((data["label"] == 0).sum()),
        "down": int((data["label"] == 1).sum()),
    }


@st.cache_resource(show_spinner=False)
def get_extractor():
    return PoseExtractor(static_image_mode=True)


def make_detector(model_name, smoothing):
    detector = FallDetector(model_name)
    return SmoothedDetector(detector) if smoothing else detector


def open_camera(index):
    """Open a local webcam, trying the Windows backends first."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform.startswith("win") else []
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            return cap
        cap.release()
    cap = cv2.VideoCapture(index)
    return cap if cap.isOpened() else None


def live_stats_html(result, fps, frames):
    if result is None:
        return (
            '<div class="card"><div class="result-head">'
            '<span class="badge badge-none">Waiting for a person</span>'
            f'<span class="conf">{fps:.0f} fps - {frames} frames</span></div></div>'
        )
    label = result["label"]
    display = "UP - standing" if label == "up" else "DOWN - fall"
    badge = "badge-up" if label == "up" else "badge-down"
    confidence = result.get("confidence")
    conf = f"{confidence * 100:.1f}% confidence" if confidence is not None else ""
    return (
        f'<div class="card"><div class="result-head">'
        f'<span class="badge {badge}"><span class="dot"></span>{display}</span>'
        f'<span class="conf">{conf} &nbsp;|&nbsp; {fps:.0f} fps &nbsp;|&nbsp; {frames} frames</span>'
        f"</div></div>"
    )


def run_live_camera(camera_index, seconds, model_name, smoothing, flip):
    """Real-time loop: webcam frame -> landmarks -> classifier -> annotated frame."""
    cap = open_camera(camera_index)
    if cap is None:
        st.error(
            "The webcam could not be opened. Check that no other app is using it, that "
            "Windows Settings > Privacy > Camera allows desktop apps, then try camera 1 or 2. "
            "You can also use Snapshot mode, or upload a video in the Video tab."
        )
        return

    detector = make_detector(model_name, smoothing)
    extractor = PoseExtractor(static_image_mode=False)
    live_cols = st.columns([1.3, 1], gap="large")
    frame_slot = live_cols[0].empty()
    info_slot = live_cols[1].empty()
    progress = st.progress(0.0, text="Opening the camera...")

    out_path = config.OUTPUT_DIR / "live_camera_session.mp4"
    writer = None
    frames = 0
    counts = {"up": 0, "down": 0, "no_person": 0}
    last_result = None
    started = time.time()

    try:
        ok, frame = cap.read()
        if not ok:
            st.error("The webcam opened but returned no frames. Try another camera index.")
            return
        height, width = frame.shape[:2]
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (width, height))

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotated, landmarks = extractor.detect(frame, flip=flip)
            if landmarks is None:
                counts["no_person"] += 1
            else:
                result = detector.predict(landmarks)
                annotate(annotated, result)
                counts[result["label"]] = counts.get(result["label"], 0) + 1
                last_result = {**result, "landmarks_found": True}
            frames += 1
            writer.write(annotated)

            elapsed = max(time.time() - started, 0.001)
            frame_slot.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", width="stretch")
            info_slot.markdown(live_stats_html(last_result, frames / elapsed, frames), unsafe_allow_html=True)
            progress.progress(min(elapsed / seconds, 1.0), text=f"Live camera: {elapsed:.0f}s of {seconds}s")
            if elapsed >= seconds:
                break
    except ModelNotTrained as error:
        st.error(str(error))
        return
    finally:
        cap.release()
        extractor.close()
        if writer is not None:
            writer.release()

    progress.empty()
    section("Session summary", f"{frames} frames processed in {time.time() - started:.1f}s.")
    stats([
        ("Frames", f"{frames}", ""),
        ("Up frames", f"{counts['up']}", "green"),
        ("Down frames", f"{counts['down']}", "red"),
        ("No person", f"{counts['no_person']}", ""),
    ])
    if last_result is not None:
        result_card(last_result)
    if out_path.exists() and frames:
        st.download_button(
            "Download this live session (mp4)",
            data=out_path.read_bytes(),
            file_name="live_camera_session.mp4",
            mime="video/mp4",
        )


# --------------------------------------------------------------------------
# sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    side_brand("PoseGuard", "Real-time fall detection")
    side_title("Classifier")
    model_name = st.selectbox(
        "Model",
        list(config.MODEL_PATHS),
        index=list(config.MODEL_PATHS).index(config.DEFAULT_MODEL),
        format_func=lambda key: f"{key} - {config.MODEL_NOTES[key]}",
    )
    smoothing = st.toggle(
        "Smooth predictions",
        value=True,
        help="Majority vote over the last 7 frames so the label stops flickering.",
    )
    flip = st.toggle(
        "Mirror the input",
        value=False,
        help="Flips the frame horizontally, like a selfie view. The webcam data was recorded "
             "mirrored, so it is worth trying on the live camera. Turn it off if MediaPipe loses "
             "the body in a photo.",
    )
    show_table = st.toggle("Show the 33 landmarks", value=False)

    side_title("Status")
    data_info = dataset_stats()
    if data_info:
        pill(f"Dataset ready", ok=True, sub=f"{data_info['rows']:,} frames")
    else:
        pill("Dataset missing", ok=False, sub="data/lab8_keypoints.csv")
    models_ok = models_ready()
    pill("Models trained" if models_ok else "Models not trained yet", ok=models_ok,
         sub=model_name if models_ok else "train first")

# --------------------------------------------------------------------------
# hero
# --------------------------------------------------------------------------
hero(
    eyebrow="MediaPipe Pose - 33 landmarks - scikit-learn",
    title_html="PoseGuard",
    kicker="Real-time fall detection",
    subtitle=(
        "MediaPipe turns each frame into 33 body landmarks, a MinMaxScaler normalises the 33 y "
        "values, and a trained classifier decides between up and down. The same pipeline runs on "
        "a photo, a video or your live webcam."
    ),
    chips=[
        ("Real time", True),
        ("ML decision only", True),
        ("5 classifiers", False),
        ("Image / video / camera", False),
    ],
)

ready, train_error = ensure_models()
if not ready:
    st.error(
        "The classifiers could not be trained automatically, so detection is off. "
        f"Run `python scripts/train.py` in the project folder. Details: {train_error}"
    )

tab_image, tab_video, tab_camera, tab_train, tab_about = st.tabs(
    ["📷  Image", "🎬  Video", "🖥️  Camera", "🧪  Train", "ℹ️  How it works"]
)

# --------------------------------------------------------------------------
# image tab
# --------------------------------------------------------------------------
with tab_image:
    section("Single image", "Upload a photo and the trained classifier labels every body it finds.")
    uploaded_image = st.file_uploader("Photo (jpg / jpeg / png)", type=["jpg", "jpeg", "png"], key="image")
    if uploaded_image is None:
        empty_state(
            "No photo yet",
            "Drop a JPG or PNG above. MediaPipe draws the 33 landmarks, then the trained "
            "classifier labels the body up or down and shows its class probabilities.",
        )
    if uploaded_image is not None:
        frame = read_image(uploaded_image)
        if frame is None:
            st.error("That file could not be read as an image. Try a jpg or png.")
        else:
            with st.spinner("Extracting landmarks and classifying..."):
                try:
                    annotated, result = detect_image(
                        frame, detector=make_detector(model_name, smoothing), flip=flip
                    )
                except ModelNotTrained as error:
                    annotated, result = None, None
                    st.error(str(error))
            if result is not None:
                image_col, result_col = st.columns([1.4, 1], gap="large")
                with image_col:
                    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width="stretch")
                with result_col:
                    result_card(result)
                if show_table and result.get("landmarks_found"):
                    with st.expander("The 33 landmarks for this frame", expanded=True):
                        extractor = get_extractor()
                        _, landmarks = extractor.detect(frame, flip=flip, draw=False)
                        if landmarks is not None:
                            table = pd.DataFrame(
                                landmarks, columns=["x", "y", "z", "visibility"]
                            ).round(4)
                            table.index.name = "landmark"
                            st.dataframe(table, width="stretch")

# --------------------------------------------------------------------------
# video tab
# --------------------------------------------------------------------------
with tab_video:
    section("Video file", "Process a whole clip and download the annotated video plus a per-frame CSV.")
    uploaded_video = st.file_uploader(
        "Video (mp4 / avi / mov / mkv)", type=["mp4", "avi", "mov", "mkv"], key="video"
    )
    if uploaded_video is None:
        empty_state(
            "No video yet",
            "Drop a clip above and press Run. Every frame goes through the same pipeline, and "
            "you get the annotated video plus a CSV with the label of each frame.",
        )
    if uploaded_video is not None:
        if st.button("Run on this video", type="primary"):
            with st.spinner("Processing frames..."):
                temp_dir = config.OUTPUT_DIR / "tmp_video"
                temp_dir.mkdir(parents=True, exist_ok=True)
                input_path = temp_dir / "input.mp4"
                input_path.write_bytes(uploaded_video.getbuffer())
                output_path = config.OUTPUT_DIR / f"{Path(uploaded_video.name).stem}_annotated.mp4"
                progress = st.progress(0.0, text="Processing...")
                try:
                    summary = process_video(
                        input_path,
                        output_path,
                        detector=make_detector(model_name, smoothing),
                        flip=flip,
                        progress_cb=lambda value: progress.progress(
                            value, text=f"Processing... {value * 100:.0f}%"
                        ),
                    )
                except ModelNotTrained as error:
                    summary = None
                    st.error(str(error))
                progress.empty()

            if summary:
                stats([
                    ("Frames", f"{summary['frames']}", ""),
                    ("Up frames", f"{summary['counts']['up']}", "green"),
                    ("Down frames", f"{summary['counts']['down']}", "red"),
                    ("Fall ratio", f"{summary['down_ratio'] * 100:.1f}%", ""),
                ])
                preview_frames = sample_frames(output_path, count=3)
                if preview_frames:
                    frame_cols = st.columns(len(preview_frames), gap="small")
                    for column, (frame_index, rgb) in zip(frame_cols, preview_frames):
                        with column:
                            st.image(rgb, width="stretch")
                            st.caption(f"frame {frame_index}")
                st.video(str(output_path))
                st.caption(
                    "The browser preview depends on the codec; the downloaded mp4 plays in any "
                    "Windows player."
                )
                download_cols = st.columns(2)
                with download_cols[0]:
                    st.download_button(
                        "Download the annotated video",
                        data=output_path.read_bytes(),
                        file_name=output_path.name,
                        mime="video/mp4",
                        width="stretch",
                    )
                labels_csv = Path(summary["labels_csv"])
                with download_cols[1]:
                    st.download_button(
                        "Download the per-frame labels (CSV)",
                        data=labels_csv.read_bytes(),
                        file_name=labels_csv.name,
                        mime="text/csv",
                        width="stretch",
                    )

# --------------------------------------------------------------------------
# camera tab
# --------------------------------------------------------------------------
with tab_camera:
    section(
        "Camera",
        "Live mode classifies your webcam frame by frame. Snapshot mode takes a single shot in the browser.",
    )
    camera_mode = st.segmented_control(
        "Camera mode",
        ["Live (real time)", "Snapshot"],
        default="Live (real time)",
        key="camera_mode",
        label_visibility="collapsed",
    ) or "Live (real time)"

    if camera_mode.startswith("Live"):
        control_cols = st.columns([1, 1.4], gap="medium")
        with control_cols[0]:
            camera_index = st.selectbox("Camera", [0, 1, 2], index=0, key="camera_index")
        with control_cols[1]:
            run_seconds = st.segmented_control(
                "Run for (seconds)", [10, 20, 30, 60], default=20, key="live_seconds"
            ) or 20
        st.caption(
            "The webcam is read on this computer, so the app must run locally with "
            "`streamlit run app.py`. Use the browser Stop button to end a session early."
        )
        if st.button("Start live camera", type="primary", key="live_start"):
            run_live_camera(camera_index, run_seconds, model_name, smoothing, flip)
        with st.expander("Camera not opening?"):
            st.markdown(
                """
- Close any other app that is using the camera (Zoom, Teams, the Camera app).
- Windows: Settings > Privacy & security > Camera, and allow desktop apps to use the camera.
- Try camera 1 or 2 in the list above; some laptops expose the front camera as the second device.
- If it still fails, switch to Snapshot mode: that uses the browser camera instead of OpenCV.
                """
            )

    else:
        st.caption(
            "The browser asks for camera permission the first time. Snapshot mode needs the app "
            "to run on localhost."
        )
        camera_col, tip_col = st.columns([1.3, 1], gap="large")
        with camera_col:
            camera_photo = None
            try:
                camera_photo = st.camera_input("Take a snapshot")
            except Exception as error:  # noqa: BLE001
                st.error(f"The camera widget is not available in this browser session: {error}")
        with tip_col:
            if camera_photo is None:
                empty_state(
                    "How snapshot mode works",
                    "Press Take Photo under the preview, then the frame goes through MediaPipe "
                    "and the trained classifier. If the preview stays black, allow camera access "
                    "for this page and reload.",
                )
            else:
                st.caption("Snapshot captured. The result is below.")

        if camera_photo is not None:
            frame = read_image(camera_photo)
            if frame is None:
                st.error("That snapshot could not be read. Please take it again.")
            else:
                with st.spinner("Extracting landmarks and classifying..."):
                    try:
                        annotated, result = detect_image(
                            frame, detector=make_detector(model_name, smoothing), flip=flip
                        )
                    except ModelNotTrained as error:
                        annotated, result = None, None
                        st.error(str(error))
                if result is not None:
                    image_col, result_col = st.columns([1.4, 1], gap="large")
                    with image_col:
                        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width="stretch")
                    with result_col:
                        result_card(result)

# --------------------------------------------------------------------------
# train tab
# --------------------------------------------------------------------------
with tab_train:
    section(
        "Train the models",
        "MinMaxScaler, an 85 / 15 split, five classifiers, and joblib files in models/.",
    )
    if data_info:
        stats([
            ("Rows", f"{data_info['rows']:,}", ""),
            ("Up frames", f"{data_info['up']:,}", "green"),
            ("Down frames", f"{data_info['down']:,}", "red"),
            ("Features", "33 y values", "small"),
        ])
    else:
        st.warning("data/lab8_keypoints.csv is missing, so there is nothing to train on.")

    if st.button("Train the models now", type="primary", key="train_now"):
        with st.spinner("Training..."):
            try:
                results = train()
                ensure_models.clear()
                st.session_state["train_results"] = results
            except Exception as error:  # noqa: BLE001
                st.error(f"Training failed: {type(error).__name__}: {error}")

    results = st.session_state.get("train_results")
    if results is None and config.METRICS_PATH.exists():
        import json

        try:
            results = json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))["models"]
        except Exception:  # noqa: BLE001
            results = None

    if results:
        ordered = sorted(results.items(), key=lambda item: -item[1]["test_accuracy"])
        rows = [
            (
                f"{name} - {config.MODEL_NOTES[name]}",
                f"{scores['train_accuracy']:.4f}",
                f"{scores['test_accuracy']:.4f}",
                f"{scores['f1_down']:.4f}",
            )
            for name, scores in ordered
        ]
        data_table(["Model", "Train accuracy", "Test accuracy", "F1 (down)"], rows, highlight=0)
        best = ordered[0][0]
        callout(
            f"Best model on the held-out split: <b>{best}</b> "
            f"({ordered[0][1]['test_accuracy'] * 100:.2f}% test accuracy).",
            tone="good",
        )
        chosen = st.segmented_control(
            "Confusion matrix for", list(results), default=best, key="cm_model"
        ) or best
        matrix = results[chosen]["confusion_matrix"]
        data_table(
            ["", "predicted up", "predicted down"],
            [
                ("actual up", str(matrix[0][0]), str(matrix[0][1])),
                ("actual down", str(matrix[1][0]), str(matrix[1][1])),
            ],
        )

# --------------------------------------------------------------------------
# about tab
# --------------------------------------------------------------------------
with tab_about:
    section("How the pipeline works", "Every step follows the lab notebook, and the decision is always the model.")
    flow([
        ("MediaPipe Pose",
         "Each frame produces 33 body landmarks, from the nose down to the ankles."),
        ("Feature vector",
         "Only the y coordinate of each landmark is kept, multiplied by 720 to match the "
         "scale the dataset was recorded on. One frame equals one row of 33 numbers."),
        ("MinMaxScaler",
         "The same scaler fitted during training is applied to every new frame."),
        ("Trained classifier",
         "KNN, SVC, Logistic Regression, Gaussian Naive Bayes or Gradient Boosting returns "
         "up or down plus the class probabilities. No thresholds, distances or angles are used."),
        ("Smoothing",
         "A majority vote over the last 7 frames keeps the label steady while the model runs."),
        ("Runs everywhere",
         "The same detector is used for a single image, a whole video and the live webcam loop."),
    ])
    st.markdown(
        '<div class="note">Classes follow the order used for training: up = 0 (standing), '
        "down = 1 (falling). Models are saved with joblib in models/, next to minmax.joblib. "
        "PoseGuard follows the Lab 8 (Pose Estimation) exercise from the course: MediaPipe Pose "
        "landmarks plus the same five classifiers.</div>",
        unsafe_allow_html=True,
    )
