import cv2
from ultralytics import YOLO

# Load pretrained YOLO model
model = YOLO("yolo11n.pt")

# Read video
cap = cv2.VideoCapture("sample.mp4")

# Read first frame
ret, frame = cap.read()

cap.release()

if not ret:
    print("Could not read frame")
    exit()

# Perform object detection
results = model(frame)

# Process detection results
for result in results:

    boxes = result.boxes

    for box in boxes:

        # Get class ID
        class_id = int(box.cls[0])

        # Detect only persons
        if class_id == 0:

            # Bounding box coordinates
            x1, y1, x2, y2 = map(
                int, box.xyxy[0]
            )

            # Confidence score
            confidence = float(box.conf[0])

            # Calculate center
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            print("Person detected")

            print("Bounding Box:", x1, y1, x2, y2)
            print("Center:", center_x, center_y)
            print("Confidence:", confidence)

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Draw center point
            cv2.circle(
                frame,
                (center_x, center_y),
                5,
                (0, 0, 255),
                -1
            )

# Display result using Matplotlib
import matplotlib.pyplot as plt

frame_rgb = cv2.cvtColor(
    frame,
    cv2.COLOR_BGR2RGB
)

plt.imshow(frame_rgb)
plt.title("YOLO Person Detection")
plt.axis("off")
plt.show()
