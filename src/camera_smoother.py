import json
import os
import math


# --------------------------------
# 1. Configuration
# --------------------------------

ALPHA = 0.15


# --------------------------------
# 2. Exponential Moving Average
# --------------------------------

def ema(current, previous, alpha):

    return (
        alpha * current
        + (1 - alpha) * previous
    )


# --------------------------------
# 3. Smooth individual scene
# --------------------------------

def smooth_scene(targets, alpha):

    if not targets:
        return targets

    previous_x = None
    previous_y = None

    for target in targets:

        current_x = target["target_x"]
        current_y = target["target_y"]

        if current_x is None or current_y is None:

            raise ValueError(
                "Missing coordinates detected"
            )

        # Initialize first frame

        if previous_x is None:

            smoothed_x = current_x
            smoothed_y = current_y

        else:

            smoothed_x = ema(
                current_x,
                previous_x,
                alpha
            )

            smoothed_y = ema(
                current_y,
                previous_y,
                alpha
            )

        # Store smoothed coordinates

        target["smoothed_x"] = round(
            smoothed_x, 3
        )

        target["smoothed_y"] = round(
            smoothed_y, 3
        )

        # Update previous state

        previous_x = smoothed_x
        previous_y = smoothed_y

    return targets


# --------------------------------
# 4. Calculate average movement
# --------------------------------

def calculate_movement(targets, x_key, y_key):

    if len(targets) < 2:
        return 0.0

    total_distance = 0.0

    for i in range(1, len(targets)):

        previous = targets[i - 1]
        current = targets[i]

        dx = current[x_key] - previous[x_key]
        dy = current[y_key] - previous[y_key]

        distance = math.hypot(dx, dy)

        total_distance += distance

    return total_distance / (len(targets) - 1)


# --------------------------------
# 5. Process all scenes
# --------------------------------

def smooth_camera_targets(json_path, alpha):

    if not 0 < alpha <= 1:

        raise ValueError(
            "Alpha must be between 0 and 1"
        )

    with open(json_path, "r") as file:

        scenes = json.load(file)

    for scene in scenes:

        targets = scene["targets"]

        raw_movement = calculate_movement(
            targets,
            "target_x",
            "target_y"
        )

        scene["targets"] = smooth_scene(
            targets,
            alpha
        )

        smoothed_movement = calculate_movement(
            targets,
            "smoothed_x",
            "smoothed_y"
        )

        reduction = 0.0

        if raw_movement > 0:

            reduction = (
                (raw_movement - smoothed_movement)
                / raw_movement
            ) * 100

        scene["smoothing"] = {
            "method": "EMA",
            "alpha": alpha,
            "raw_avg_movement": round(
                raw_movement, 3
            ),
            "smoothed_avg_movement": round(
                smoothed_movement, 3
            ),
            "movement_reduction_percent": round(
                reduction, 2
            )
        }

        print(
            f"Scene {scene['scene_id']} | "
            f"Raw: {raw_movement:.2f} px | "
            f"Smoothed: {smoothed_movement:.2f} px | "
            f"Reduction: {reduction:.2f}%"
        )

    return scenes


# --------------------------------
# 6. Execute and save output
# --------------------------------

if __name__ == "__main__":

    data = smooth_camera_targets(
        "output/interpolated_targets.json",
        ALPHA
    )

    os.makedirs("output", exist_ok=True)

    with open(
        "output/smoothed_targets.json", "w"
    ) as file:

        json.dump(data, file, indent=4)

    print("\nCamera smoothing completed!")