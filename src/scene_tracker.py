import cv2
import json
import os

from scene_detector import detect_scenes
from object_tracker import track_objects, reset_tracker


def track_scenes(video_path):

    scenes = detect_scenes(video_path)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Unable to open video")

    scene_data = []

    try:
        for i, (start, end) in enumerate(scenes):

            scene_id = i + 1
            start_frame = start.frame_num
            end_frame = end.frame_num

            reset_tracker()

            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

            trajectories = {}

            print(f"Tracking Scene {scene_id}")

            for frame_id in range(start_frame, end_frame):

                ret, frame = cap.read()

                if not ret:
                    raise RuntimeError(
                        f"Unable to read frame {frame_id}"
                    )

                objects = track_objects(frame)

                for obj in objects:

                    track_id = obj["track_id"]

                    x1, y1, x2, y2 = obj["bbox"]

                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2

                    object_id = f"S{scene_id}_ID{track_id}"

                    if track_id not in trajectories:

                        trajectories[track_id] = {
                            "track_id": track_id,
                            "object_id": object_id,
                            "label": obj["label"],
                            "positions": []
                        }

                    trajectories[track_id]["positions"].append({
                        "frame_id": frame_id,
                        "bbox": obj["bbox"],
                        "center": [cx, cy],
                        "confidence": obj["confidence"]
                    })

            scene_data.append({
                "scene_id": scene_id,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "tracks": list(trajectories.values())
            })

    finally:
        cap.release()

    return scene_data


if __name__ == "__main__":

    data = track_scenes("input/test2.mp4")

    os.makedirs("output", exist_ok=True)

    with open("output/scene_tracks.json", "w") as file:
        json.dump(data, file, indent=4)

    print("Scene tracking completed successfully!")