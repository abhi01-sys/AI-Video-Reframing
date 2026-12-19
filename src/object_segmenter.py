import cv2
import json
import numpy as np
import os
import time

from segmentation_model import (
    load_segmentation_model,
    DEVICE
)

from segmentation_test import extract_frame


# --------------------------------
# 1. Configuration
# --------------------------------

VIDEO_PATH = "input/test2.mp4"

JSON_PATH = "output/scene_importance.json"

OUTPUT_DIR = "output/multi_segmentation"

FRAME_ID = 250

MAX_OBJECTS = 2


# --------------------------------
# 2. Build frame-wise object index
# --------------------------------

def build_object_index(json_path):

    with open(json_path, "r") as file:
        scenes = json.load(file)

    frame_index = {}

    for scene in scenes:

        for obj in scene["important_objects"]:

            for pos in obj["positions"]:

                frame_id = pos["frame_id"]

                if frame_id not in frame_index:
                    frame_index[frame_id] = []

                frame_index[frame_id].append({

                    "object_id": obj["object_id"],

                    "label": obj["label"],

                    "importance_score":
                        obj["importance_score"],

                    "bbox": pos["bbox"],

                    "confidence": pos["confidence"]

                })

    return frame_index


# --------------------------------
# 3. Select important objects
# --------------------------------

def select_objects(objects, max_objects):

    ranked_objects = sorted(
        objects,
        key=lambda obj: obj["importance_score"],
        reverse=True
    )

    return ranked_objects[:max_objects]


# --------------------------------
# 4. Segment multiple objects
# --------------------------------

def segment_objects(model, frame, objects):

    if not objects:
        return [], 0.0

    bboxes = [
        obj["bbox"] for obj in objects
    ]

    start_time = time.perf_counter()

    results = model.predict(
        source=frame,
        bboxes=bboxes,
        device=DEVICE,
        verbose=False
    )

    inference_time = (
        time.perf_counter() - start_time
    )

    if not results or results[0].masks is None:

        raise RuntimeError(
            "No segmentation masks generated"
        )

    masks = (
        results[0]
        .masks.data
        .cpu()
        .numpy()
    )

    if len(masks) != len(objects):

        raise RuntimeError(
            "Mask count does not match object count"
        )

    height, width = frame.shape[:2]

    segmented_objects = []

    for obj, mask in zip(objects, masks):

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
            foreground_pixels / mask.size
        ) * 100

        segmented_objects.append({

            "object_id": obj["object_id"],

            "label": obj["label"],

            "bbox": obj["bbox"],

            "importance_score":
                obj["importance_score"],

            "mask": mask,

            "foreground_pixels":
                foreground_pixels,

            "coverage": round(coverage, 3)

        })

    return segmented_objects, inference_time


# --------------------------------
# 5. Visualize multiple masks
# --------------------------------

def visualize_masks(frame, segmented_objects):

    overlay = frame.copy()

    colors = [
        (0, 255, 0),
        (255, 0, 0),
        (0, 0, 255),
        (0, 255, 255)
    ]

    for i, obj in enumerate(segmented_objects):

        color = colors[i % len(colors)]

        mask = obj["mask"]

        overlay[mask == 1] = color

    result = cv2.addWeighted(
        frame,
        0.6,
        overlay,
        0.4,
        0
    )

    for i, obj in enumerate(segmented_objects):

        color = colors[i % len(colors)]

        x1, y1, x2, y2 = obj["bbox"]

        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            result,
            f"{obj['label']} {obj['object_id']}",
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

    return result


# --------------------------------
# 6. Execute
# --------------------------------

if __name__ == "__main__":

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    model = load_segmentation_model()

    frame_index = build_object_index(
        JSON_PATH
    )

    frame = extract_frame(
        VIDEO_PATH,
        FRAME_ID
    )

    available_objects = frame_index.get(
        FRAME_ID,
        []
    )

    selected_objects = select_objects(
        available_objects,
        MAX_OBJECTS
    )

    if not selected_objects:
        raise RuntimeError("No objects selected")

    print(f"\nFrame ID: {FRAME_ID}")

    print(
        f"Selected objects: "
        f"{len(selected_objects)}"
    )

    segmented_objects, inference_time = (
        segment_objects(
            model,
            frame,
            selected_objects
        )
    )

    result = visualize_masks(
        frame,
        segmented_objects
    )

    cv2.imwrite(
        f"{OUTPUT_DIR}/overlay.jpg",
        result
    )

    for obj in segmented_objects:

        object_id = obj["object_id"]

        cv2.imwrite(
            f"{OUTPUT_DIR}/{object_id}_mask.png",
            obj["mask"] * 255
        )

        print(f"\nObject ID: {object_id}")
        print(f"Label: {obj['label']}")
        print(f"Coverage: {obj['coverage']}%")

    print(
        f"\nInference time: "
        f"{inference_time:.2f} seconds"
    )

    print("Multi-object segmentation completed!")