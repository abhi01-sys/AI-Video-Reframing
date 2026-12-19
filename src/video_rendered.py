import cv2
import json
import os


# --------------------------------
# 1. Configuration
# --------------------------------

OUTPUT_WIDTH = 1080
OUTPUT_HEIGHT = 1920


# --------------------------------
# 2. Load camera coordinates
# --------------------------------

def load_camera_path(json_path):

    with open(json_path, "r") as file:
        scenes = json.load(file)

    camera_path = {}

    for scene in scenes:

        for target in scene["targets"]:

            frame_id = target["frame_id"]

            if frame_id in camera_path:
                raise ValueError(
                    f"Duplicate frame: {frame_id}"
                )

            camera_path[frame_id] = (
                target["smoothed_x"],
                target["smoothed_y"]
            )

    return camera_path


# --------------------------------
# 3. Calculate crop dimensions
# --------------------------------

def calculate_crop_size(width, height):

    k = min(width // 9, height // 16)

    if k <= 0:
        raise ValueError("Invalid frame dimensions")

    crop_width = 9 * k
    crop_height = 16 * k

    return crop_width, crop_height


# --------------------------------
# 4. Calculate crop boundaries
# --------------------------------

def calculate_crop_bounds(
    cx, cy, width, height,
    crop_width, crop_height
):

    x1 = round(cx - crop_width / 2)
    y1 = round(cy - crop_height / 2)

    # Boundary clamping

    x1 = max(0, min(x1, width - crop_width))
    y1 = max(0, min(y1, height - crop_height))

    x2 = x1 + crop_width
    y2 = y1 + crop_height

    return x1, y1, x2, y2


# --------------------------------
# 5. Render vertical video
# --------------------------------

def render_video(video_path, json_path, output_path):

    camera_path = load_camera_path(json_path)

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
            raise ValueError("Invalid video FPS")

        crop_width, crop_height = calculate_crop_size(
            width, height
        )

        os.makedirs(
            os.path.dirname(output_path) or ".",
            exist_ok=True
        )

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            output_path,
            fourcc,
            fps,
            (OUTPUT_WIDTH, OUTPUT_HEIGHT)
        )

        if not writer.isOpened():
            raise RuntimeError(
                "Unable to initialize video writer"
            )

        print(f"Original resolution: {width}x{height}")
        print(f"Crop resolution: {crop_width}x{crop_height}")
        print(f"Output resolution: {OUTPUT_WIDTH}x{OUTPUT_HEIGHT}")
        print(f"FPS: {fps}")

        frame_id = 0

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            # Retrieve smoothed camera coordinates

            if frame_id not in camera_path:

                raise ValueError(
                    f"Missing camera target for frame {frame_id}"
                )

            cx, cy = camera_path[frame_id]

            # Calculate valid cropping boundaries

            x1, y1, x2, y2 = calculate_crop_bounds(
                cx,
                cy,
                width,
                height,
                crop_width,
                crop_height
            )

            # Extract Region of Interest

            cropped_frame = frame[y1:y2, x1:x2]

            # Resize to output resolution

            resized_frame = cv2.resize(
                cropped_frame,
                (OUTPUT_WIDTH, OUTPUT_HEIGHT),
                interpolation=cv2.INTER_LINEAR
            )

            # Write processed frame

            writer.write(resized_frame)

            frame_id += 1

            if frame_id % 30 == 0:

                print(
                    f"Rendered {frame_id}/{total_frames} frames"
                )

        if frame_id != len(camera_path):

            raise RuntimeError(
                "Rendered frame count does not match camera path"
            )

        print(f"\nTotal rendered frames: {frame_id}")

    finally:

        cap.release()

        if writer is not None:
            writer.release()

    print("Video rendering completed!")
    print(f"Saved at: {output_path}")


# --------------------------------
# 6. Execute
# --------------------------------

if __name__ == "__main__":

    render_video(
        "input/test2.mp4",
        "output/smoothed_targets.json",
        "output/smoothed_video.mp4"
    )