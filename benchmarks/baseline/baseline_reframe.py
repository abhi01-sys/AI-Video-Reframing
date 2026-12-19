import cv2
import os
from ultralytics import YOLO
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from audio_merger import merge_audio
# --------------------------------
# 1. Initialize model and video
# --------------------------------

model = YOLO("yolo11n.pt")

video_path = "input/test2.mp4"
output_dir = "output/benchmarks/baseline"
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "baseline_silent.mp4")

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError("Could not open input video")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30

# --------------------------------
# 2. Initialize output video
# --------------------------------

output_width = 1080
output_height = 1920

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    output_path,
    fourcc,
    fps,
    (output_width, output_height)
)

if not out.isOpened():
    raise RuntimeError("Could not create output video")

# --------------------------------
# 3. Initialize crop parameters
# --------------------------------

crop_width = int(height * 9 / 16)

if crop_width > width:
    raise ValueError(
        "Input is too narrow for full-height 9:16 cropping"
    )

previous_center_x = width // 2

alpha = 0.25

frame_count = 0

# --------------------------------
# > Adding Subject Persistent tool
# --------------------------------

selected_track_id = None
missing_frames = 0
max_missing_seconds = 1.0
max_missing_frames = max(1, round(fps * max_missing_seconds))


# --------------------------------
# 4. Process video frame by frame
# --------------------------------

while cap.isOpened():

    persons = []
    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0],
        verbose=False
    )

    # --------------------------------
    # 5. Collect all tracked persons
    # --------------------------------

    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            if box.id is None:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            track_id = int(box.id[0])

            persons.append({
                "track_id": track_id,
                "center_x": (x1 + x2) // 2,
                "area": (x2 - x1) * (y2 - y1)
            })
    # --------------------------------
    # 6. Persistent subject selection
    # --------------------------------

    target_center_x = previous_center_x
    selected_person = None

    if selected_track_id is not None:

        for person in persons:

            if person["track_id"] == selected_track_id:
                selected_person = person
                break

        if selected_person is not None:

            target_center_x = selected_person["center_x"]
            missing_frames = 0

        else:

            missing_frames += 1

            if missing_frames >= max_missing_frames:
                selected_track_id = None
                missing_frames = 0

    if selected_track_id is None and persons:
        selected_person = max(
            persons,
            key=lambda person: person["area"]
        )

        selected_track_id = selected_person["track_id"]
        target_center_x = selected_person["center_x"]
        missing_frames = 0

    # --------------------------------
    # 7. Smooth crop movement
    # --------------------------------

    smoothed_center_x = (
            alpha * target_center_x
            + (1 - alpha) * previous_center_x
    )

    previous_center_x = smoothed_center_x

    # --------------------------------
    # 8. Calculate crop boundaries
    # --------------------------------

    left = int(
        smoothed_center_x - crop_width / 2
    )

    left = max(
        0,
        min(left, width - crop_width)
    )

    right = left + crop_width

    # Extract vertical crop
    cropped_frame = frame[
        0:height,
        left:right
    ]

    # --------------------------------
    # 9. Resize to 1080 x 1920
    # --------------------------------

    vertical_frame = cv2.resize(
        cropped_frame,
        (output_width, output_height)
    )

    # --------------------------------
    # 10. Save output frame
    # --------------------------------

    out.write(vertical_frame)
    if frame_count % 30 == 0:
        print(
            f"Processed: {frame_count} frames | "
            f"Target ID: {selected_track_id} | "
            f"Missing frames: {missing_frames}"
        )



# --------------------------------
# 11. Release resources
# --------------------------------

cap.release()
out.release()

final_output_path = os.path.join(output_dir, "baseline_final.mp4")
merge_audio(video_path, output_path, final_output_path)

print(f"Output: {final_output_path}")