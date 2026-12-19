import cv2
import torch
import json
import os
import time

from PIL import Image

from grounding_model import (
    load_grounding_model,
    DEVICE
)


# --------------------------------
# 1. Configuration
# --------------------------------

VIDEO_PATH = "input/sample.mp4"

FRAME_ID = 250

TEXT_PROMPT = "person."

BOX_THRESHOLD = 0.35

TEXT_THRESHOLD = 0.25

OUTPUT_DIR = "output/grounding_detection"


# --------------------------------
# 2. Extract video frame
# --------------------------------

def extract_frame(video_path, frame_id):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Unable to open video")

    cap.set(
        cv2.CAP_PROP_POS_FRAMES,
        frame_id
    )

    ret, frame = cap.read()

    cap.release()

    if not ret:
        raise RuntimeError("Unable to extract frame")

    return frame


# --------------------------------
# 3. Text-guided object detection
# --------------------------------

def detect_objects(
    processor,
    model,
    frame,
    text_prompt
):

    height, width = frame.shape[:2]

    # Convert OpenCV BGR to RGB

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    image = Image.fromarray(rgb_frame)

    start_time = time.perf_counter()

    # Preprocess image and text

    inputs = processor(
        images=image,
        text=text_prompt,
        return_tensors="pt"
    ).to(DEVICE)

    # Model inference

    with torch.inference_mode():

        outputs = model(**inputs)

    # Convert raw predictions

    results = (
        processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=BOX_THRESHOLD,
            text_threshold=TEXT_THRESHOLD,
            target_sizes=[(height, width)]
        )
    )

    inference_time = (
        time.perf_counter() - start_time
    )

    result = results[0]

    labels = result.get("text_labels")

    if labels is None:
        labels = result["labels"]

    detections = []

    for box, score, label in zip(
        result["boxes"],
        result["scores"],
        labels
    ):

        x1, y1, x2, y2 = map(
            int,
            box.tolist()
        )

        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(0, min(x2, width - 1))
        y2 = max(0, min(y2, height - 1))

        detections.append({

            "label": str(label),

            "confidence": round(
                float(score.item()), 4
            ),

            "bbox": [x1, y1, x2, y2],

            "center": [
                (x1 + x2) // 2,
                (y1 + y2) // 2
            ]

        })

    return detections, inference_time


# --------------------------------
# 4. Visualize detections
# --------------------------------

def visualize_detections(frame, detections):

    output = frame.copy()

    for obj in detections:

        x1, y1, x2, y2 = obj["bbox"]

        label = (
            f"{obj['label']} "
            f"{obj['confidence']:.2f}"
        )

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

        cv2.putText(
            output,
            label,
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    return output


# --------------------------------
# 5. Execute
# --------------------------------

if __name__ == "__main__":

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    processor, model = load_grounding_model()

    frame = extract_frame(
        VIDEO_PATH,
        FRAME_ID
    )

    detections, inference_time = detect_objects(
        processor,
        model,
        frame,
        TEXT_PROMPT
    )

    annotated_frame = visualize_detections(
        frame,
        detections
    )

    cv2.imwrite(
        f"{OUTPUT_DIR}/original_frame.jpg",
        frame
    )

    cv2.imwrite(
        f"{OUTPUT_DIR}/detected_frame.jpg",
        annotated_frame
    )

    metadata = {

        "video_path": VIDEO_PATH,

        "frame_id": FRAME_ID,

        "text_prompt": TEXT_PROMPT,

        "box_threshold": BOX_THRESHOLD,

        "text_threshold": TEXT_THRESHOLD,

        "total_detections": len(detections),

        "processing_time": round(
            inference_time, 3
        ),

        "objects": detections

    }

    with open(
        f"{OUTPUT_DIR}/detections.json",
        "w"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\nGROUNDING DINO RESULTS")

    print(f"Frame ID: {FRAME_ID}")

    print(f"Prompt: {TEXT_PROMPT}")

    print(
        f"Detected objects: {len(detections)}"
    )

    print(
        f"Processing time: "
        f"{inference_time:.2f} sec"
    )

    for obj in detections:

        print(obj)

    print("\nDetection completed!")