import cv2
import json
import numpy as np
import os
import time

from segmentation_model import (
    load_segmentation_model,
    DEVICE
)


# --------------------------------
# 1. Configuration
# --------------------------------

VIDEO_PATH = "input/test2.mp4"

JSON_PATH = "output/camera_targets.json"

FRAME_ID = 20

OUTPUT_DIR = "output/segmentation"


# --------------------------------
# 2. Extract video frame
# --------------------------------

def extract_frame(video_path, frame_id):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Unable to open video")

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)

    ret, frame = cap.read()

    cap.release()

    if not ret:
        raise RuntimeError("Unable to extract frame")

    return frame


# --------------------------------
# 3. Retrieve bounding box
# --------------------------------

def get_bbox(json_path, frame_id):

    with open(json_path, "r") as file:
        scenes = json.load(file)

    for scene in scenes:

        for target in scene["targets"]:

            if target["frame_id"] == frame_id:

                bbox = target["bbox"]

                if bbox is None:
                    raise ValueError(
                        "Bounding box unavailable"
                    )

                return bbox

    raise ValueError("Frame not found")


# --------------------------------
# 4. Generate segmentation mask
# --------------------------------

def segment_object(model, frame, bbox):

    start_time = time.perf_counter()

    results = model.predict(
        source=frame,
        bboxes=[bbox],
        device=DEVICE,
        verbose=False
    )

    inference_time = (
        time.perf_counter() - start_time
    )

    if not results or results[0].masks is None:

        raise RuntimeError(
            "No segmentation mask generated"
        )

    mask = (
        results[0]
        .masks.data[0]
        .cpu()
        .numpy()
    )

    height, width = frame.shape[:2]

    if mask.shape != (height, width):

        mask = cv2.resize(
            mask.astype(np.float32),
            (width, height),
            interpolation=cv2.INTER_NEAREST
        )

    mask = (mask > 0.5).astype(np.uint8)

    return mask, inference_time


# --------------------------------
# 5. Visualize segmentation
# --------------------------------

def create_overlay(frame, mask):

    overlay = frame.copy()

    overlay[mask == 1] = (0, 255, 0)

    result = cv2.addWeighted(
        frame,
        0.6,
        overlay,
        0.4,
        0
    )

    return result


# --------------------------------
# 6. Execute
# --------------------------------

if __name__ == "__main__":

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    model = load_segmentation_model()

    frame = extract_frame(
        VIDEO_PATH,
        FRAME_ID
    )

    bbox = get_bbox(
        JSON_PATH,
        FRAME_ID
    )

    print(f"\nFrame ID: {FRAME_ID}")
    print(f"Bounding box: {bbox}")
    print(f"Frame shape: {frame.shape}")

    mask, inference_time = segment_object(
        model,
        frame,
        bbox
    )

    overlay = create_overlay(
        frame,
        mask
    )

    cv2.imwrite(
        f"{OUTPUT_DIR}/original_frame.jpg",
        frame
    )

    cv2.imwrite(
        f"{OUTPUT_DIR}/binary_mask.png",
        mask * 255
    )

    cv2.imwrite(
        f"{OUTPUT_DIR}/segmentation_overlay.jpg",
        overlay
    )

    foreground_pixels = np.count_nonzero(mask)

    total_pixels = mask.size

    coverage = (
        foreground_pixels / total_pixels
    ) * 100

    print(f"Mask shape: {mask.shape}")

    print(
        f"Inference time: "
        f"{inference_time:.2f} seconds"
    )

    print(f"Foreground pixels: {foreground_pixels}")

    print(f"Object coverage: {coverage:.2f}%")

    print("\nSegmentation completed successfully!")