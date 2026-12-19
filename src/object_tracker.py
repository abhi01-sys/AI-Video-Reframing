import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

def reset_tracker():
    predictor = getattr(model, "predictor", None)

    if predictor is not None:
        trackers = getattr(predictor, "trackers", [])

        for tracker in trackers:
            tracker.reset()

def track_objects(frame):

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.1,
        verbose=False
    )

    tracked_objects = []

    for box in results[0].boxes:

        if box.id is None:
            continue

        track_id = int(box.id.item())

        class_id = int(box.cls.item())

        label = model.names[class_id]

        confidence = float(box.conf.item())

        x1, y1, x2, y2 = map(
            int, box.xyxy[0].tolist()
        )

        tracked_objects.append({
            "track_id": track_id,
            "class_id": class_id,
            "label": label,
            "confidence": round(confidence, 3),
            "bbox": [x1, y1, x2, y2]
        })

    return tracked_objects


if __name__ == "__main__":

    cap = cv2.VideoCapture("input/test2.mp4")

    if not cap.isOpened():
        raise RuntimeError("Unable to open video")

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        objects = track_objects(frame)

        for obj in objects:

            x1, y1, x2, y2 = obj["bbox"]

            track_id = obj["track_id"]

            label = obj["label"]

            text = f"{label} ID: {track_id}"

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                text,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        cv2.imshow("Object Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()