from ultralytics import YOLO

model = YOLO("yolo11n.pt")


def detect_objects(frame, confidence=0.5):

    results = model(
        frame,
        conf=confidence,
        verbose=False
    )

    objects = []

    for box in results[0].boxes:

        class_id = int(box.cls.item())

        label = model.names[class_id]

        conf = float(box.conf.item())

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        obj = {
            "class_id": class_id,
            "label": label,
            "confidence": round(conf, 3),
            "bbox": [
                int(x1),
                int(y1),
                int(x2),
                int(y2)
            ]
        }

        objects.append(obj)

    return objects

if __name__ == "__main__":

    import cv2
    import json

    cap = cv2.VideoCapture("input/test2.mp4")

    ret, frame = cap.read()

    if ret:
        objects = detect_objects(frame)

        print(json.dumps(objects, indent=4))

    else:
        print("Unable to read video")

    cap.release()