import cv2
import json
import os
import time
import gc
import argparse

import numpy as np

from grounding_model import load_grounding_model

from grounding_detector import (
    extract_frame,
    detect_objects,
    visualize_detections
)

from segmentation_model import (
    load_segmentation_model,
    DEVICE
)


# --------------------------------
# 1. Configuration
# --------------------------------

VIDEO_PATH = "input/test2.mp4"

FRAME_ID = 255

TEXT_PROMPT = "person."

OUTPUT_DIR = "output/grounded_sam"

MAX_OBJECTS = 2


# --------------------------------
# 2. Select relevant detections
# --------------------------------

def select_detections(detections, max_objects):

    valid_objects = []

    for obj in detections:

        x1, y1, x2, y2 = obj["bbox"]

        if x2 > x1 and y2 > y1:

            valid_objects.append(obj)

    valid_objects.sort(
        key=lambda obj: obj["confidence"],
        reverse=True
    )

    return valid_objects[:max_objects]


# --------------------------------
# 3. Generate segmentation masks
# --------------------------------

def segment_detections(model, frame, detections):

    if not detections:
        return [], 0.0

    height, width = frame.shape[:2]

    bboxes = [
        obj["bbox"]
        for obj in detections
    ]

    start_time = time.perf_counter()

    results = model.predict(
        source=frame,
        bboxes=bboxes,
        device=DEVICE,
        verbose=False
    )

    result = results[0]

    if result.masks is None:

        raise RuntimeError(
            "SAM did not return masks"
        )

    masks = result.masks.data.cpu().numpy()

    if len(masks) != len(detections):

        raise RuntimeError(
            "Bounding box and mask count mismatch"
        )

    segmented_objects = []

    for obj, mask in zip(detections, masks):

        if mask.shape != (height, width):

            mask = cv2.resize(
                mask.astype(np.float32),
                (width, height),
                interpolation=cv2.INTER_NEAREST
            )

        mask = (mask > 0.5).astype(np.uint8)

        foreground_pixels = int(
            np.count_nonzero(mask)
        )

        coverage = (
            foreground_pixels /
            mask.size * 100
        )

        segmented_objects.append({

            "label": obj["label"],

            "confidence": obj["confidence"],

            "bbox": obj["bbox"],

            "mask": mask,

            "foreground_pixels":
                foreground_pixels,

            "coverage": round(coverage, 4)

        })

    elapsed_time = (
        time.perf_counter() - start_time
    )

    return segmented_objects, elapsed_time


# --------------------------------
# 4. Visualize segmentation
# --------------------------------

def visualize_masks(frame, segmented_objects):

    colors = [
        (0, 255, 0),
        (255, 0, 0),
        (0, 0, 255),
        (0, 255, 255)
    ]

    overlay = frame.copy()

    for i, obj in enumerate(segmented_objects):

        color = colors[i % len(colors)]

        mask = obj["mask"]

        overlay[mask == 1] = color

    output = cv2.addWeighted(
        frame,
        0.6,
        overlay,
        0.4,
        0
    )

    for i, obj in enumerate(segmented_objects):

        x1, y1, x2, y2 = obj["bbox"]

        color = colors[i % len(colors)]

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            output,
            obj["label"],
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    return output


# --------------------------------
# 5. Save results
# --------------------------------

def save_results(
    frame,
    detections,
    segmented_objects,
    frame_id,
    prompt,
    detection_time,
    segmentation_time
):

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    metadata_objects = []

    for i, obj in enumerate(segmented_objects):

        mask_path = os.path.join(
            OUTPUT_DIR,
            f"object_{i + 1}_mask.png"
        )

        if not cv2.imwrite(
            mask_path,
            obj["mask"] * 255
        ):
            raise RuntimeError(
                "Unable to save mask"
            )

        metadata_objects.append({

            "object_id": i + 1,

            "label": obj["label"],

            "confidence": obj["confidence"],

            "bbox": obj["bbox"],

            "foreground_pixels":
                obj["foreground_pixels"],

            "coverage": obj["coverage"],

            "mask_path":
                mask_path.replace("\\", "/"),

            "status": (
                "segmented"
                if obj["foreground_pixels"] > 0
                else "empty_mask"
            )

        })

    detected_frame = visualize_detections(
        frame,
        detections
    )

    segmented_frame = visualize_masks(
        frame,
        segmented_objects
    )

    images = {
        "original_frame.jpg": frame,
        "detected_frame.jpg": detected_frame,
        "segmented_frame.jpg": segmented_frame
    }

    for filename, image in images.items():

        if not cv2.imwrite(
            os.path.join(OUTPUT_DIR, filename),
            image
        ):
            raise RuntimeError(
                f"Unable to save {filename}"
            )

    metadata = {

        "video_path": VIDEO_PATH,

        "frame_id": frame_id,

        "text_prompt": prompt,

        "total_detections": len(detections),

        "segmented_objects": sum(
            obj["foreground_pixels"] > 0
            for obj in segmented_objects
        ),

        "detection_time": round(
            detection_time, 4
        ),

        "segmentation_time": round(
            segmentation_time, 4
        ),

        "combined_processing_time": round(
            detection_time + segmentation_time,
            4
        ),

        "objects": metadata_objects

    }

    with open(
        f"{OUTPUT_DIR}/grounded_sam.json",
        "w"
    ) as file:

        json.dump(metadata, file, indent=4)

    return metadata


# --------------------------------
# 6. Main execution
# --------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--frame",
        type=int,
        default=FRAME_ID
    )

    parser.add_argument(
        "--prompt",
        type=str,
        default=TEXT_PROMPT
    )

    parser.add_argument(
        "--max-objects",
        type=int,
        default=MAX_OBJECTS
    )

    args = parser.parse_args()

    if args.max_objects <= 0:
        parser.error("--max-objects must be positive")

    prompt = args.prompt.strip().lower()

    if not prompt:
        parser.error("--prompt cannot be empty")

    if not prompt.endswith("."):
        prompt += "."

    frame = extract_frame(
        VIDEO_PATH,
        args.frame
    )

    # Stage 1: Grounding DINO

    processor, grounding_model = (
        load_grounding_model()
    )

    detections, detection_time = detect_objects(
        processor,
        grounding_model,
        frame,
        prompt
    )

    selected_objects = select_detections(
        detections,
        args.max_objects
    )

    print(
        f"\nDetected objects: {len(detections)}"
    )

    print(
        f"Selected objects: {len(selected_objects)}"
    )

    # Release Grounding DINO before loading SAM

    del grounding_model
    del processor

    gc.collect()

    # Stage 2: SAM 2

    if selected_objects:

        sam_model = load_segmentation_model()

        segmented_objects, segmentation_time = (
            segment_detections(
                sam_model,
                frame,
                selected_objects
            )
        )

        del sam_model

        gc.collect()

    else:

        segmented_objects = []

        segmentation_time = 0.0

        print("No matching objects detected.")

    # Stage 3: Save results

    metadata = save_results(
        frame,
        detections,
        segmented_objects,
        args.frame,
        prompt,
        detection_time,
        segmentation_time
    )

    print("\nGROUNDED SAM RESULTS")

    for key, value in metadata.items():

        if key != "objects":

            print(f"{key}: {value}")

    print("\nGrounded SAM completed!")