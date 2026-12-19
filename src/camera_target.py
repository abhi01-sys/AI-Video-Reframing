import json
import os

# --------------------------------
# 1. Create frame-wise object index
# --------------------------------

def build_frame_index(objects):

    frame_index = {}

    for obj in objects:

        for pos in obj["positions"]:

            frame_id = pos["frame_id"]

            if frame_id not in frame_index:
                frame_index[frame_id] = []

            frame_index[frame_id].append({
                "object_id": obj["object_id"],
                "label": obj["label"],
                "importance_score": obj["importance_score"],
                "center": pos["center"],
                "bbox": pos["bbox"],
                "confidence": pos["confidence"]
            })

    return frame_index

# --------------------------------
# 2. Select camera target
# --------------------------------

def select_target(objects, primary_object):

    # No object available
    if not objects:
        return None, "missing"

    # Search for primary object
    for obj in objects:

        if obj["object_id"] == primary_object:
            return obj, "primary"

    # Select highest-ranked available object
    best_object = max(
        objects,
        key=lambda obj: obj["importance_score"]
    )

    return best_object, "fallback"

# --------------------------------
# 3. Generate camera targets
# --------------------------------

def generate_camera_targets(json_path):

    with open(json_path, "r") as file:
        scenes = json.load(file)

    camera_data = []

    for scene in scenes:

        scene_id = scene["scene_id"]
        start_frame = scene["start_frame"]
        end_frame = scene["end_frame"]

        primary_object = scene["primary_object"]

        objects = scene["important_objects"]

        frame_index = build_frame_index(objects)

        targets = []

        primary_count = 0
        fallback_count = 0
        missing_count = 0

        for frame_id in range(start_frame, end_frame):

            available_objects = frame_index.get(
                frame_id, []
            )

            target, source = select_target(
                available_objects,
                primary_object
            )

            if source == "primary":
                primary_count += 1

            elif source == "fallback":
                fallback_count += 1

            else:
                missing_count += 1

            if target is not None:

                targets.append({
                    "frame_id": frame_id,
                    "object_id": target["object_id"],
                    "label": target["label"],
                    "target_x": target["center"][0],
                    "target_y": target["center"][1],
                    "bbox": target["bbox"],
                    "source": source
                })

            else:

                targets.append({
                    "frame_id": frame_id,
                    "object_id": None,
                    "label": None,
                    "target_x": None,
                    "target_y": None,
                    "bbox": None,
                    "source": "missing"
                })

        camera_data.append({
            "scene_id": scene_id,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "primary_object": primary_object,
            "total_frames": end_frame - start_frame,
            "primary_frames": primary_count,
            "fallback_frames": fallback_count,
            "missing_frames": missing_count,
            "targets": targets
        })

        print(
            f"Scene {scene_id} | "
            f"Primary: {primary_count} | "
            f"Fallback: {fallback_count} | "
            f"Missing: {missing_count}"
        )

    return camera_data

# --------------------------------
# 4. Execute and save output
# --------------------------------

if __name__ == "__main__":

    data = generate_camera_targets(
        "output/scene_importance.json"
    )

    os.makedirs("output", exist_ok=True)

    with open("output/camera_targets.json", "w") as file:

        json.dump(data, file, indent=4)

    print("\nCamera target generation completed!")