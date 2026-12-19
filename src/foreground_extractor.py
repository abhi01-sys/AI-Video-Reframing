import cv2
import numpy as np
import json
import os
import time


# --------------------------------
# 1. Configuration
# --------------------------------

VIDEO_PATH = "input/test2.mp4"

JSON_PATH = (
    "output/scene_segmentation/"
    "segmentation_metadata.json"
)

OUTPUT_DIR = "output/foreground"

PNG_DIR = f"{OUTPUT_DIR}/transparent_frames"

OUTPUT_VIDEO = f"{OUTPUT_DIR}/foreground_video.mp4"


# --------------------------------
# 2. Build frame-wise mask index
# --------------------------------

def build_mask_index(json_path):

    with open(json_path, "r") as file:

        scenes = json.load(file)

    mask_index = {}

    for scene in scenes:

        for frame in scene["frames"]:

            frame_id = frame["frame_id"]

            if frame_id in mask_index:

                raise ValueError(
                    f"Duplicate frame: {frame_id}"
                )

            mask_index[frame_id] = frame

    return mask_index


# --------------------------------
# 3. Load segmentation mask
# --------------------------------

def load_mask(mask_path, width, height):

    mask = cv2.imread(
        mask_path,
        cv2.IMREAD_GRAYSCALE
    )

    if mask is None:

        raise RuntimeError(
            f"Unable to load mask: {mask_path}"
        )

    if mask.shape != (height, width):

        mask = cv2.resize(
            mask,
            (width, height),
            interpolation=cv2.INTER_NEAREST
        )

    mask = (mask > 127).astype(np.uint8) * 255

    return mask


# --------------------------------
# 4. Extract foreground
# --------------------------------

def extract_foreground(frame, mask):

    foreground = cv2.bitwise_and(
        frame,
        frame,
        mask=mask
    )

    return foreground


# --------------------------------
# 5. Create transparent image
# --------------------------------

def create_transparent_image(frame, mask):

    bgra = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2BGRA
    )

    bgra[:, :, 3] = mask

    return bgra


# --------------------------------
# 6. Process complete video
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

        expected_ids = set(range(total_frames))

        if set(mask_index) != expected_ids:

            raise ValueError(
                "Incomplete segmentation metadata. "
                "Process all scenes first."
            )

        os.makedirs(PNG_DIR, exist_ok=True)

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

        extracted_frames = 0

        missing_frames = 0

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

                extracted_frames += 1

            else:

                mask = np.zeros(
                    (height, width),
                    dtype=np.uint8
                )

                missing_frames += 1

            foreground = extract_foreground(
                frame,
                mask
            )

            transparent = create_transparent_image(
                frame,
                mask
            )

            png_path = os.path.join(
                PNG_DIR,
                f"frame_{frame_id:06d}.png"
            )

            if not cv2.imwrite(png_path, transparent):

                raise RuntimeError(
                    f"Unable to save {png_path}"
                )

            writer.write(foreground)

            frame_id += 1

            if frame_id % 30 == 0:

                print(
                    f"Processed {frame_id}/"
                    f"{total_frames} frames"
                )

        if frame_id != total_frames:

            raise RuntimeError(
                "Processed frame count mismatch"
            )

        elapsed_time = (
            time.perf_counter() - start_time
        )

        print("\nForeground extraction completed!")

        print(f"Total frames: {frame_id}")

        print(f"Extracted frames: {extracted_frames}")

        print(f"Missing masks: {missing_frames}")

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
# 7. Execute
# --------------------------------

if __name__ == "__main__":

    process_video(
        VIDEO_PATH,
        JSON_PATH
    )