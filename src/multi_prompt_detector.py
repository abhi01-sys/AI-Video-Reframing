import cv2
import json
import os
import argparse

from collections import Counter

from grounding_model import load_grounding_model

from grounding_detector import (
    extract_frame,
    detect_objects,
    visualize_detections
)


# --------------------------------
# 1. Configuration
# --------------------------------

VIDEO_PATH = "input/sample.mp4"

FRAME_ID = 250

OUTPUT_DIR = "output/multi_prompt_detection"

DEFAULT_PROMPTS = [
    "person",
    "flower",
    "backpack",
    "sports ball",
    "chair"
]


# --------------------------------
# 2. Prepare combined text prompt
# --------------------------------

def prepare_prompt(prompts):

    cleaned_prompts = []

    for prompt in prompts:

        prompt = prompt.strip().lower()

        prompt = prompt.rstrip(".").strip()

        if prompt and prompt not in cleaned_prompts:

            cleaned_prompts.append(prompt)

    if not cleaned_prompts:

        raise ValueError("No valid prompts provided")

    combined_prompt = ". ".join(cleaned_prompts) + "."

    return cleaned_prompts, combined_prompt


# --------------------------------
# 3. Group detected objects
# --------------------------------

def group_detections(detections):

    grouped_objects = {}

    for obj in detections:

        label = obj["label"]

        if label not in grouped_objects:

            grouped_objects[label] = []

        grouped_objects[label].append(obj)

    return grouped_objects


# --------------------------------
# 4. Multi-prompt detection
# --------------------------------

def run_detection(
    processor,
    model,
    video_path,
    frame_id,
    prompts
):

    cleaned_prompts, combined_prompt = (
        prepare_prompt(prompts)
    )

    print(f"\nFrame ID: {frame_id}")

    print(f"Combined prompt: {combined_prompt}")

    frame = extract_frame(
        video_path,
        frame_id
    )

    detections, processing_time = detect_objects(
        processor,
        model,
        frame,
        combined_prompt
    )

    grouped_objects = group_detections(
        detections
    )

    label_counts = Counter(
        obj["label"]
        for obj in detections
    )

    annotated_frame = visualize_detections(
        frame,
        detections
    )

    metadata = {

        "video_path": video_path,

        "frame_id": frame_id,

        "requested_prompts": cleaned_prompts,

        "combined_prompt": combined_prompt,

        "total_detections": len(detections),

        "unique_detected_labels": len(
            grouped_objects
        ),

        "processing_time": round(
            processing_time, 4
        ),

        "label_counts": dict(label_counts),

        "objects": detections,

        "grouped_objects": grouped_objects
    }

    return frame, annotated_frame, metadata


# --------------------------------
# 5. Save results
# --------------------------------

def save_results(frame, annotated_frame, metadata):

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    original_path = os.path.join(
        OUTPUT_DIR,
        "original_frame.jpg"
    )

    detected_path = os.path.join(
        OUTPUT_DIR,
        "detected_frame.jpg"
    )

    if not cv2.imwrite(original_path, frame):

        raise RuntimeError("Unable to save frame")

    if not cv2.imwrite(detected_path, annotated_frame):

        raise RuntimeError("Unable to save detections")

    with open(
        f"{OUTPUT_DIR}/detections.json",
        "w"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )


# --------------------------------
# 6. Execute
# --------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--frame",
        type=int,
        default=FRAME_ID
    )

    parser.add_argument(
        "--prompts",
        nargs="+",
        default=DEFAULT_PROMPTS
    )

    args = parser.parse_args()

    processor, model = load_grounding_model()

    frame, annotated_frame, metadata = run_detection(
        processor,
        model,
        VIDEO_PATH,
        args.frame,
        args.prompts
    )

    save_results(
        frame,
        annotated_frame,
        metadata
    )

    print("\nMULTI-PROMPT DETECTION RESULTS")

    print(
        f"Total detections: "
        f"{metadata['total_detections']}"
    )

    print(
        f"Unique labels: "
        f"{metadata['unique_detected_labels']}"
    )

    print(
        f"Processing time: "
        f"{metadata['processing_time']} sec"
    )

    print("\nDetected categories:")

    for label, count in metadata["label_counts"].items():

        print(f"{label}: {count}")

    print("\nMulti-prompt detection completed!")