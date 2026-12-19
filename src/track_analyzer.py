import json
import os
import math
import cv2


# --------------------------------
# 1. Configuration
# --------------------------------

MIN_TRACK_FRAMES = 5
MIN_AVG_CONFIDENCE = 0.4

CATEGORY_WEIGHTS = {
    "person": 1.0,
    "dog": 0.8,
    "cat": 0.8,
    "car": 0.7,
    "motorcycle": 0.7,
    "bicycle": 0.7,
    "sports ball": 0.8,
    "cell phone": 0.6,
    "apple": 0.5,
    "bench": 0.3,
    "chair": 0.3
}


# --------------------------------
# 2. Calculate track features
# --------------------------------

def calculate_features(track, scene_frames,
                       frame_width, frame_height):

    positions = track["positions"]
    num_frames = len(positions)

    # Average confidence
    avg_confidence = sum(
        pos["confidence"] for pos in positions
    ) / num_frames

    # Fraction of scene covered
    duration_score = min(
        num_frames / scene_frames, 1.0
    )

    # Average bounding box area
    total_area = 0

    for pos in positions:

        x1, y1, x2, y2 = pos["bbox"]

        # Keep coordinates inside frame
        x1 = max(0, min(x1, frame_width))
        x2 = max(0, min(x2, frame_width))
        y1 = max(0, min(y1, frame_height))
        y2 = max(0, min(y2, frame_height))

        area = max(0, x2 - x1) * max(0, y2 - y1)

        total_area += area

    avg_area = total_area / num_frames

    area_score = avg_area / (
        frame_width * frame_height
    )

    # Category importance
    category_score = CATEGORY_WEIGHTS.get(
        track["label"], 0.5
    )

    # Object movement
    total_distance = 0
    elapsed_frames = 0

    for i in range(1, num_frames):

        x1, y1 = positions[i - 1]["center"]
        x2, y2 = positions[i]["center"]

        distance = math.hypot(x2 - x1, y2 - y1)

        total_distance += distance

        elapsed_frames += (
            positions[i]["frame_id"]
            - positions[i - 1]["frame_id"]
        )

    avg_movement = (
        total_distance / max(1, elapsed_frames)
    )

    frame_diagonal = math.hypot(
        frame_width, frame_height
    )

    movement_score = min(
        avg_movement / (0.02 * frame_diagonal),
        1.0
    )

    return {
        "avg_confidence": avg_confidence,
        "duration_score": duration_score,
        "area_score": area_score,
        "category_score": category_score,
        "movement_score": movement_score
    }


# --------------------------------
# 3. Calculate importance score
# --------------------------------

def calculate_importance(features):

    score = (
        0.25 * features["avg_confidence"]
        + 0.30 * features["duration_score"]
        + 0.20 * features["area_score"]
        + 0.15 * features["category_score"]
        + 0.10 * features["movement_score"]
    )

    return round(score, 4)


# --------------------------------
# 4. Analyze all scenes
# --------------------------------

def analyze_tracks(json_path, video_path):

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

    analyzed_scenes = []

    for scene in scenes:

        scene_id = scene["scene_id"]

        scene_frames = (
            scene["end_frame"] - scene["start_frame"]
        )

        if scene_frames <= 0:
            raise ValueError("Invalid scene duration")

        important_objects = []

        rejected_objects = []

        for track in scene["tracks"]:

            num_frames = len(track["positions"])

            # Filter short tracks
            if num_frames < MIN_TRACK_FRAMES:

                rejected_objects.append({
                    "object_id": track["object_id"],
                    "reason": "Short track"
                })

                continue

            features = calculate_features(
                track,
                scene_frames,
                frame_width,
                frame_height
            )

            # Filter low-confidence tracks
            if features["avg_confidence"] < MIN_AVG_CONFIDENCE:

                rejected_objects.append({
                    "object_id": track["object_id"],
                    "reason": "Low confidence"
                })

                continue

            importance = calculate_importance(features)

            important_objects.append({
                "object_id": track["object_id"],
                "track_id": track["track_id"],
                "label": track["label"],
                "tracked_frames": num_frames,
                "features": {
                    key: round(value, 4)
                    for key, value in features.items()
                },
                "importance_score": importance,
                "positions": track["positions"]
            })

        # Sort by descending importance
        important_objects.sort(
            key=lambda obj: obj["importance_score"],
            reverse=True
        )

        # Select highest-scoring object
        primary_object = None

        if important_objects:
            primary_object = important_objects[0]["object_id"]

        analyzed_scenes.append({
            "scene_id": scene_id,
            "start_frame": scene["start_frame"],
            "end_frame": scene["end_frame"],
            "total_tracks": len(scene["tracks"]),
            "retained_tracks": len(important_objects),
            "rejected_tracks": len(rejected_objects),
            "primary_object": primary_object,
            "important_objects": important_objects,
            "rejected_objects": rejected_objects
        })

        print(
            f"Scene {scene_id} | "
            f"Retained: {len(important_objects)} | "
            f"Rejected: {len(rejected_objects)} | "
            f"Primary: {primary_object}"
        )

    return analyzed_scenes


# --------------------------------
# 5. Execute and save JSON
# --------------------------------

if __name__ == "__main__":

    data = analyze_tracks(
        "output/scene_tracks.json",
        "input/test2.mp4"
    )

    os.makedirs("output", exist_ok=True)

    with open("output/scene_importance.json", "w") as file:
        json.dump(data, file, indent=4)

    print("\nTrack analysis completed successfully!")