import json
import os
import cv2


# --------------------------------
# 1. Check whether target is valid
# --------------------------------

def is_valid(target):

    return (
        target["target_x"] is not None
        and target["target_y"] is not None
    )


# --------------------------------
# 2. Linear interpolation
# --------------------------------

def linear_interpolation(start, end, ratio):

    return start + ratio * (end - start)


# --------------------------------
# 3. Fill missing coordinates
# --------------------------------

def interpolate_scene(targets, frame_width, frame_height):

    n = len(targets)

    valid_indices = [
        i for i in range(n)
        if is_valid(targets[i])
    ]

    # Case 1: Entire scene has no valid target

    if not valid_indices:

        for target in targets:

            target["target_x"] = frame_width / 2
            target["target_y"] = frame_height / 2
            target["source"] = "center_default"

        return targets

    first_valid = valid_indices[0]
    last_valid = valid_indices[-1]

    # Case 2: Missing starting frames

    for i in range(first_valid):

        targets[i]["target_x"] = targets[first_valid]["target_x"]
        targets[i]["target_y"] = targets[first_valid]["target_y"]

        targets[i]["source"] = "backward_fill"

    # Case 3: Missing ending frames

    for i in range(last_valid + 1, n):

        targets[i]["target_x"] = targets[last_valid]["target_x"]
        targets[i]["target_y"] = targets[last_valid]["target_y"]

        targets[i]["source"] = "forward_fill"

    # Case 4: Missing intermediate frames

    for k in range(len(valid_indices) - 1):

        left = valid_indices[k]
        right = valid_indices[k + 1]

        # No missing frame between them

        if right - left == 1:
            continue

        x1 = targets[left]["target_x"]
        y1 = targets[left]["target_y"]

        x2 = targets[right]["target_x"]
        y2 = targets[right]["target_y"]

        for i in range(left + 1, right):

            ratio = (i - left) / (right - left)

            targets[i]["target_x"] = round(
                linear_interpolation(x1, x2, ratio),
                3
            )

            targets[i]["target_y"] = round(
                linear_interpolation(y1, y2, ratio),
                3
            )

            targets[i]["source"] = "interpolated"

    return targets


# --------------------------------
# 4. Process all scenes
# --------------------------------

def interpolate_camera_targets(json_path, video_path):

    with open(json_path, "r") as file:

        scenes = json.load(file)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Unable to open video")

    frame_width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    frame_height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    cap.release()

    if frame_width <= 0 or frame_height <= 0:
        raise RuntimeError("Invalid video dimensions")

    for scene in scenes:

        targets = scene["targets"]

        missing_before = sum(
            not is_valid(target)
            for target in targets
        )

        scene["targets"] = interpolate_scene(
            targets,
            frame_width,
            frame_height
        )

        missing_after = sum(
            not is_valid(target)
            for target in scene["targets"]
        )

        scene["original_missing_frames"] = missing_before

        scene["filled_frames"] = (
            missing_before - missing_after
        )

        scene["missing_frames"] = missing_after

        print(
            f"Scene {scene['scene_id']} | "
            f"Missing before: {missing_before} | "
            f"Filled: {missing_before - missing_after} | "
            f"Missing after: {missing_after}"
        )

    return scenes


# --------------------------------
# 5. Execute and save output
# --------------------------------

if __name__ == "__main__":

    data = interpolate_camera_targets(
        "output/camera_targets.json",
        "input/test2.mp4"
    )

    os.makedirs("output", exist_ok=True)

    with open(
        "output/interpolated_targets.json", "w"
    ) as file:

        json.dump(data, file, indent=4)

    print("\nCamera interpolation completed!")