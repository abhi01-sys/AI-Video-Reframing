import time
import json
import statistics
import hashlib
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

run_start = time.perf_counter()
model = YOLO("yolo11n.pt")

video_path = "input/test2.mp4"
output_dir = "output/benchmarks/baseline_instrumented"
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "baseline_silent.mp4")

source_hash = hashlib.sha256(Path(video_path).read_bytes()).hexdigest()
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

records = []
last_non_null_id = None
loop_start = time.perf_counter()
while cap.isOpened():
    frame_start = time.perf_counter()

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
                "bbox": [x1, y1, x2, y2],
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
    visibility = None
    if selected_person is not None:
        x1, y1, x2, y2 = selected_person["bbox"]
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        if x2 > x1 and y2 > y1:
            visibility = max(0, min(right, x2) - max(left, x1)) / (x2 - x1)
    switched = (selected_track_id is not None and last_non_null_id is not None
                and selected_track_id != last_non_null_id)
    if selected_track_id is not None:
        last_non_null_id = selected_track_id
    actual_center = (left + right) / 2
    records.append({
        "frame": frame_count,
        "timestamp_seconds": (frame_count - 1) / fps,
        "selected_track_id": selected_track_id,
        "selected_detected": selected_person is not None,
        "tracked_person_count": len(persons),
        "missing_frames": missing_frames,
        "id_transition": switched,
        "target_center_x": target_center_x,
        "crop_center_x": actual_center,
        "crop_left": left,
        "crop_right": right,
        "crop_displacement_px": abs(actual_center - records[-1]["crop_center_x"]) if records else None,
        "selected_bbox_visibility": visibility,
        "processing_ms": (time.perf_counter() - frame_start) * 1000
    })
    if frame_count % 30 == 0:
        print(
            f"Processed: {frame_count} frames | "
            f"Target ID: {selected_track_id} | "
            f"Missing frames: {missing_frames}"
        )



# --------------------------------
# 11. Release resources
# --------------------------------

loop_seconds = time.perf_counter() - loop_start
cap.release()
out.release()

final_output_path = os.path.join(output_dir, "baseline_final.mp4")
merge_audio(video_path, output_path, final_output_path)

print(f"Output: {final_output_path}")
end_to_end_seconds = time.perf_counter() - run_start
visible = [r["selected_bbox_visibility"] for r in records if r["selected_bbox_visibility"] is not None]
movement = [r["crop_displacement_px"] for r in records if r["crop_displacement_px"] is not None]
summary = {
    "phase": "121.1.2",
    "frames": len(records),
    "source_sha256": source_hash,
    "source_preserved": source_hash == hashlib.sha256(Path(video_path).read_bytes()).hexdigest(),
    "selected_detection_rate_pct": 100 * sum(r["selected_detected"] for r in records) / len(records) if records else None,
    "mean_selected_bbox_visibility_pct": 100 * statistics.mean(visible) if visible else None,
    "visibility_sample_count": len(visible),
    "target_id_transitions": sum(r["id_transition"] for r in records),
    "mean_crop_displacement_px": statistics.mean(movement) if movement else None,
    "mean_frame_processing_ms": statistics.mean(r["processing_ms"] for r in records) if records else None,
    "loop_seconds": loop_seconds,
    "processing_fps": len(records) / loop_seconds if loop_seconds else None,
    "end_to_end_seconds": end_to_end_seconds,
    "output_file": final_output_path
}
for name, data in [("frame_metrics.json", records), ("summary.json", summary)]:
    with open(os.path.join(output_dir, name), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
print(json.dumps(summary, indent=2))
