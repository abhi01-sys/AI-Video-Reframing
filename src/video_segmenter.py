import cv2
import os
import time
import numpy as np

from ultralytics.models.sam import SAM2VideoPredictor

from segmentation_test import get_bbox


# --------------------------------
# 1. Configuration
# --------------------------------

VIDEO_PATH = "input/test2.mp4"

JSON_PATH = "output/camera_targets.json"

OUTPUT_DIR = "output/video_segmentation"

SCENE_PATH = f"{OUTPUT_DIR}/scene_2.mp4"

RESULT_PATH = f"{OUTPUT_DIR}/segmented_scene_2.mp4"

START_FRAME = 98
END_FRAME = 127

MODEL_PATH = "sam2.1_t.pt"


# --------------------------------
# 2. Extract selected scene
# --------------------------------

def extract_scene(video_path, output_path,
                  start_frame, end_frame):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Unable to open video")

    fps = cap.get(cv2.CAP_PROP_FPS)

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    try:

        if not writer.isOpened():
            raise RuntimeError("Unable to create scene video")

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            start_frame
        )

        for frame_id in range(
            start_frame, end_frame
        ):

            ret, frame = cap.read()

            if not ret:
                raise RuntimeError(
                    f"Unable to read frame {frame_id}"
                )

            writer.write(frame)

    finally:

        cap.release()
        writer.release()

    print("Scene extracted successfully!")

    return fps, width, height


# --------------------------------
# 3. Initialize video predictor
# --------------------------------

def create_video_predictor():

    overrides = dict(

        model=MODEL_PATH,

        task="segment",

        mode="predict",

        device="cpu",

        imgsz=1024,

        conf=0.25,

        verbose=False

    )

    predictor = SAM2VideoPredictor(
        overrides=overrides
    )

    return predictor


# --------------------------------
# 4. Visualize segmentation
# --------------------------------

def create_overlay(frame, mask):

    height, width = frame.shape[:2]

    if mask.shape != (height, width):

        mask = cv2.resize(
            mask.astype(np.float32),
            (width, height),
            interpolation=cv2.INTER_NEAREST
        )

    mask = (mask > 0.5).astype(np.uint8)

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
# 5. Video mask propagation
# --------------------------------

def segment_video(scene_path, bbox,
                  output_path, fps,
                  width, height):

    predictor = create_video_predictor()

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    processed_frames = 0
    segmented_frames = 0

    start_time = time.perf_counter()

    try:

        if not writer.isOpened():
            raise RuntimeError("Unable to create output video")

        results = predictor(
            source=scene_path,
            bboxes=[bbox],
            stream=True
        )

        for result in results:

            frame = result.orig_img.copy()

            if (
                result.masks is not None
                and len(result.masks.data) > 0
            ):

                mask = (
                    result.masks.data[0]
                    .cpu()
                    .numpy()
                )

                frame = create_overlay(
                    frame,
                    mask
                )

                if np.any(mask > 0.5):
                    segmented_frames += 1

            writer.write(frame)

            processed_frames += 1

            print(
                f"Processed frame: "
                f"{processed_frames}"
            )

    finally:

        writer.release()

    elapsed_time = (
        time.perf_counter() - start_time
    )

    print("\nVideo segmentation completed!")

    print(f"Processed frames: {processed_frames}")

    print(f"Segmented frames: {segmented_frames}")

    print(f"Total time: {elapsed_time:.2f} seconds")

    if processed_frames > 0:

        print(
            f"Average time per frame: "
            f"{elapsed_time / processed_frames:.2f} seconds"
        )

        print(
            f"Processing FPS: "
            f"{processed_frames / elapsed_time:.2f}"
        )


# --------------------------------
# 6. Execute
# --------------------------------

if __name__ == "__main__":

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    fps, width, height = extract_scene(
        VIDEO_PATH,
        SCENE_PATH,
        START_FRAME,
        END_FRAME
    )

    bbox = get_bbox(
        JSON_PATH,
        START_FRAME
    )

    print(f"Initial bounding box: {bbox}")

    segment_video(
        SCENE_PATH,
        bbox,
        RESULT_PATH,
        fps,
        width,
        height
    )