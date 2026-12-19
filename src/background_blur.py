import cv2
import numpy as np
import os
import time

from foreground_extractor import (
    build_mask_index,
    load_mask
)

# --------------------------------
# 1. Configuration
# --------------------------------

VIDEO_PATH = "input/test2.mp4"

JSON_PATH = (
    "output/scene_segmentation/"
    "segmentation_metadata.json"
)

OUTPUT_DIR = "output/background_blur"

OUTPUT_VIDEO = (
    f"{OUTPUT_DIR}/blurred_background.mp4"
)

BLUR_KERNEL = 51

FEATHER_KERNEL = 7

# --------------------------------
# 2. Blur background
# --------------------------------

def blur_background(frame, mask):

    blurred = cv2.GaussianBlur(
        frame,
        (BLUR_KERNEL, BLUR_KERNEL),
        0
    )

    # Soften segmentation boundaries

    soft_mask = cv2.GaussianBlur(
        mask,
        (FEATHER_KERNEL, FEATHER_KERNEL),
        0
    )

    # Normalize mask to range [0, 1]

    alpha = (
        soft_mask.astype(np.float32) / 255.0
    )

    # Add channel dimension

    alpha = alpha[:, :, np.newaxis]

    # Alpha compositing

    result = (
        frame.astype(np.float32) * alpha
        +
        blurred.astype(np.float32) * (1 - alpha)
    )

    return np.clip(
        result, 0, 255
    ).astype(np.uint8)

# --------------------------------
# 3. Process video
# --------------------------------

def process_video(video_path, json_path):

    mask_index = build_mask_index(json_path)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        raise RuntimeError("Unable to open video")

    writer = None

    try:

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        fps = cap.get(cv2.CAP_PROP_FPS)

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if fps <= 0:

            raise ValueError("Invalid FPS")

        if set(mask_index) != set(range(total_frames)):

            raise ValueError(
                "Incomplete segmentation metadata"
            )

        os.makedirs(
            OUTPUT_DIR,
            exist_ok=True
        )

        writer = cv2.VideoWriter(
            OUTPUT_VIDEO,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        if not writer.isOpened():

            raise RuntimeError(
                "Unable to create output video"
            )

        frame_id = 0

        blurred_frames = 0

        fallback_frames = 0

        start_time = time.perf_counter()

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame_data = mask_index[frame_id]

            mask_path = frame_data["mask_path"]

            if mask_path is not None:

                mask = load_mask(
                    mask_path,
                    width,
                    height
                )

                result = blur_background(
                    frame,
                    mask
                )

                blurred_frames += 1

            else:

                # Preserve original frame

                result = frame

                fallback_frames += 1

            writer.write(result)

            frame_id += 1

            if frame_id % 30 == 0:

                print(
                    f"Processed {frame_id}/"
                    f"{total_frames} frames"
                )

        if frame_id != total_frames:

            raise RuntimeError(
                "Frame count mismatch"
            )

        elapsed_time = (
            time.perf_counter() - start_time
        )

        print("\nBackground blurring completed!")

        print(f"Total frames: {frame_id}")

        print(f"Blurred frames: {blurred_frames}")

        print(f"Fallback frames: {fallback_frames}")

        print(f"Processing time: {elapsed_time:.2f} sec")

        print(
            f"Processing FPS: "
            f"{frame_id / max(elapsed_time, 0.001):.2f}"
        )

    finally:

        cap.release()

        if writer is not None:

            writer.release()

# --------------------------------
# 4. Execute
# --------------------------------

if __name__ == "__main__":

    process_video(
        VIDEO_PATH,
        JSON_PATH
    )