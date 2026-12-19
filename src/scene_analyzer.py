import cv2
import json
import os

from scene_detector import detect_scenes
from object_detector import detect_objects


def analyze_scenes(video_path, sample_interval=10):

    if sample_interval <= 0:
        raise ValueError("Sample interval must be positive")

    scenes = detect_scenes(video_path)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Unable to open video")

    scene_data = []

    try:
        for i, (start, end) in enumerate(scenes):

            start_frame = start.frame_num
            end_frame = end.frame_num

            print(f"Analyzing Scene {i + 1}")

            frame_data = []

            for frame_id in range(
                start_frame, end_frame, sample_interval
            ):

                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)

                ret, frame = cap.read()

                if not ret:
                    raise RuntimeError(
                        f"Unable to read frame {frame_id}"
                    )

                objects = detect_objects(frame)

                frame_data.append({
                    "frame_id": frame_id,
                    "objects": objects
                })

            scene_data.append({
                "scene_id": i + 1,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "start_time": start.get_timecode(),
                "end_time": end.get_timecode(),
                "duration": round(
                    end.seconds - start.seconds, 3
                ),
                "sampled_frames": frame_data
            })

    finally:
        cap.release()

    return scene_data


if __name__ == "__main__":

    video_path = "input/test2.mp4"

    data = analyze_scenes(video_path)

    os.makedirs("output", exist_ok=True)

    with open("output/scene_objects.json", "w") as file:
        json.dump(data, file, indent=4)

    print("Scene analysis completed successfully!")