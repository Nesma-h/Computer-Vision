"""Optional: the YOLOv8/v9 pose variant from the lab videos (tracking + keypoints).

Requires:  pip install ultralytics
"""
import cv2

KEYPOINT_IDS = list(range(18))  # 0..17, same as the lab code


def run_yolo_pose(video_path, output_path, model_path="yolov8n-pose.pt", confidence=0.4):
    try:
        from ultralytics import YOLO
        from ultralytics.utils.plotting import Annotator
    except ImportError as error:
        raise ImportError("Install ultralytics first:  pip install ultralytics") from error

    model = YOLO(model_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open the video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotator = Annotator(frame, line_width=2)
            results = model.track(frame, iou=0.5, persist=True, tracker="bytetrack.yaml", verbose=False)

            if results and results[0].boxes is not None and results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu()
                keypoints = results[0].keypoints.xy
                track_ids = results[0].boxes.id.int().cpu().tolist()
                confidences = results[0].boxes.conf.tolist()

                for box, keypoint, track_id, score in zip(boxes, keypoints, track_ids, confidences):
                    if score <= confidence:
                        continue
                    annotator.draw_specific_points(keypoint, KEYPOINT_IDS, [width, height], 4)
                    annotator.box_label(box, label=str(track_id), color=(255, 0, 0))

            writer.write(frame)
    finally:
        cap.release()
        writer.release()

    return str(output_path)
