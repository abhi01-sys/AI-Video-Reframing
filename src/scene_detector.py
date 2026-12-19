from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector

import json
import os


def detect_scenes(video_path, threshold=27.0):

    video = open_video(video_path)

    scene_manager = SceneManager()

    scene_manager.add_detector(
        ContentDetector(threshold=threshold)
    )

    scene_manager.detect_scenes(
        video=video,
        show_progress=True
    )

    scene_list = scene_manager.get_scene_list(
        start_in_scene=True
    )

    return scene_list

def save_scene_metadata(scenes, output_path):

    scene_data = []

    for i, (start, end) in enumerate(scenes):

        scene = {
            "scene_id": i + 1,
            "start_time": start.get_timecode(),
            "end_time": end.get_timecode(),
            "start_frame": start.frame_num,
            "end_frame": end.frame_num,
            "duration": round(
                end.seconds - start.seconds, 3
            )
        }

        scene_data.append(scene)

    os.makedirs(
        os.path.dirname(output_path) or ".",
        exist_ok=True
    )

    with open(output_path, "w") as file:
        json.dump(scene_data, file, indent=4)

    return scene_data

if __name__ == "__main__":

    video_path = "input/test2.mp4"

    scenes = detect_scenes(video_path)

    print(f"\nTotal scenes: {len(scenes)}")

    for i, (start, end) in enumerate(scenes):

        print(f"\nScene {i + 1}")
        print(f"Start time: {start.get_timecode()}")
        print(f"End time: {end.get_timecode()}")
        print(f"Start frame: {start.frame_num}")
        print(f"End frame: {end.frame_num}")

    save_scene_metadata(scenes, "output/scenes.json")

    print("Scene metadata saved successfully!")