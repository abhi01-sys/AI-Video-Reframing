import cv2
import json
import os
import time
import numpy as np
import argparse
import gc

from video_segmenter import (
    extract_scene,
    create_video_predictor
)


# --------------------------------
# 1. Configuration
# --------------------------------

VIDEO_PATH = "input/test2.mp4"

JSON_PATH = "output/scene_importance.json"

OUTPUT_DIR = "output/scene_segmentation"


# --------------------------------
# 2. Retrieve primary object
# --------------------------------

def get_primary_object(scene):

    primary_id = scene["primary_object"]

    for obj in scene["important_objects"]:

        if obj["object_id"] == primary_id:

            return obj

    return None


# --------------------------------
# 3. Convert mask to binary format
# --------------------------------

def prepare_mask(mask, width, height):

    mask = mask.cpu().numpy()

    if mask.shape != (height, width):

        mask = cv2.resize(
            mask.astype(np.float32),
            (width, height),
            interpolation=cv2.INTER_NEAREST
        )

    return (mask > 0.5).astype(np.uint8)


# --------------------------------
# 4. Segment an individual scene
# --------------------------------

def segment_scene(video_path, scene):

    scene_id = scene["scene_id"]

    start_frame = scene["start_frame"]

    end_frame = scene["end_frame"]

    primary = get_primary_object(scene)

    scene_result = {

        "scene_id": scene_id,

        "start_frame": start_frame,

        "end_frame": end_frame,

        "primary_object": scene["primary_object"],

        "prompt_frame": None,

        "processed_frames": 0,

        "segmented_frames": 0,

        "processing_time": 0.0,

        "frames": []

    }

    if primary is None or not primary["positions"]:

        for frame_id in range(start_frame, end_frame):

            scene_result["frames"].append({

                "frame_id": frame_id,

                "mask_path": None,

                "status": "no_primary_object"

            })

        return scene_result

    object_id = primary["object_id"]

    positions = sorted(
        primary["positions"],
        key=lambda pos: pos["frame_id"]
    )

    initial_position = positions[0]

    prompt_frame = initial_position["frame_id"]

    bbox = initial_position["bbox"]

    scene_result["prompt_frame"] = prompt_frame

    scene_dir = os.path.join(
        OUTPUT_DIR,
        f"scene_{scene_id}"
    )

    mask_dir = os.path.join(
        scene_dir,
        "masks"
    )

    os.makedirs(mask_dir, exist_ok=True)

    scene_path = os.path.join(
        scene_dir,
        "scene_clip.mp4"
    )

    # Record frames before the initial prompt

    for frame_id in range(start_frame, prompt_frame):

        scene_result["frames"].append({

            "frame_id": frame_id,

            "mask_path": None,

            "status": "before_prompt"

        })

    # Extract video from the initial prompt

    fps, width, height = extract_scene(
        video_path,
        scene_path,
        prompt_frame,
        end_frame
    )

    print(f"\nProcessing Scene {scene_id}")

    print(f"Primary object: {object_id}")

    print(f"Prompt frame: {prompt_frame}")

    print(f"Initial bbox: {bbox}")

    # Fresh temporal state for every scene

    predictor = create_video_predictor()

    start_time = time.perf_counter()

    processed_frames = 0

    segmented_frames = 0

    results = predictor(
        source=scene_path,
        bboxes=[bbox],
        stream=True
    )

    try:

        for local_frame, result in enumerate(results):

            global_frame = prompt_frame + local_frame

            if global_frame >= end_frame:

                raise RuntimeError(
                    "Unexpected extra prediction frame"
                )

            frame_data = {

                "frame_id": global_frame,

                "object_id": object_id,

                "label": primary["label"],

                "mask_path": None,

                "foreground_pixels": 0,

                "coverage": 0.0,

                "status": "missing_mask"

            }

            if (
                result.masks is not None
                and len(result.masks.data) > 0
            ):

                mask = prepare_mask(
                    result.masks.data[0],
                    width,
                    height
                )

                foreground_pixels = int(
                    np.count_nonzero(mask)
                )

                if foreground_pixels > 0:

                    mask_path = os.path.join(
                        mask_dir,
                        f"frame_{global_frame:06d}.png"
                    )

                    saved = cv2.imwrite(
                        mask_path,
                        mask * 255
                    )

                    if not saved:

                        raise RuntimeError(
                            f"Unable to save {mask_path}"
                        )

                    frame_data["mask_path"] = (
                        mask_path.replace("\\", "/")
                    )

                    frame_data["foreground_pixels"] = (
                        foreground_pixels
                    )

                    frame_data["coverage"] = round(
                        foreground_pixels / mask.size * 100,
                        3
                    )

                    frame_data["status"] = "segmented"

                    segmented_frames += 1

            scene_result["frames"].append(frame_data)

            processed_frames += 1

            print(
                f"Scene {scene_id} | "
                f"Frame {global_frame} | "
                f"{frame_data['status']}"
            )

    finally:

        results.close()

        del results
        del predictor

        gc.collect()

    expected_frames = end_frame - prompt_frame

    if processed_frames != expected_frames:

        raise RuntimeError(
            f"Expected {expected_frames} frames, "
            f"processed {processed_frames}"
        )

    elapsed_time = time.perf_counter() - start_time

    scene_result["processed_frames"] = processed_frames

    scene_result["segmented_frames"] = segmented_frames

    scene_result["processing_time"] = round(
        elapsed_time, 3
    )

    scene_result["processing_fps"] = round(
        processed_frames / max(elapsed_time, 0.001),
        3
    )

    print(f"\nScene {scene_id} completed!")

    print(f"Processed frames: {processed_frames}")

    print(f"Segmented frames: {segmented_frames}")

    print(f"Processing time: {elapsed_time:.2f} sec")

    return scene_result


# --------------------------------
# 5. Scene-aware pipeline
# --------------------------------

# --------------------------------
# 5. Scene-aware pipeline with resume
# --------------------------------

def segment_scenes(video_path, json_path,
                   selected_scene_ids=None):

    with open(json_path, "r") as file:
        scenes = json.load(file)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    output_path = os.path.join(
        OUTPUT_DIR,
        "segmentation_metadata.json"
    )

    completed_scenes = {}

    # Load previous progress

    if os.path.exists(output_path):

        with open(output_path, "r") as file:
            existing_data = json.load(file)

        for scene in existing_data:

            completed_scenes[scene["scene_id"]] = scene

    print(
        "Existing scenes:",
        sorted(completed_scenes.keys())
    )

    for scene in scenes:

        scene_id = scene["scene_id"]

        if (
            selected_scene_ids is not None
            and scene_id not in selected_scene_ids
        ):
            continue

        existing = completed_scenes.get(scene_id)

        # Validate previously completed scene

        if existing is not None:

            expected_ids = set(range(
                scene["start_frame"],
                scene["end_frame"]
            ))

            actual_ids = {
                frame["frame_id"]
                for frame in existing["frames"]
            }

            masks_exist = all(
                os.path.isfile(frame["mask_path"])
                for frame in existing["frames"]
                if frame["mask_path"] is not None
            )

            if (
                expected_ids == actual_ids
                and len(existing["frames"]) == len(expected_ids)
                and masks_exist
                and existing["primary_object"] == scene["primary_object"]
            ):

                print(
                    f"Scene {scene_id} already completed. "
                    "Skipping..."
                )

                continue

        # Process incomplete scene

        result = segment_scene(
            video_path,
            scene
        )

        completed_scenes[scene_id] = result

        segmentation_data = sorted(
            completed_scenes.values(),
            key=lambda scene: scene["scene_id"]
        )

        # Atomic checkpoint saving

        temp_path = output_path + ".tmp"

        with open(temp_path, "w") as file:

            json.dump(
                segmentation_data,
                file,
                indent=4
            )

        os.replace(temp_path, output_path)

        print(f"Scene {scene_id} progress saved!")

    return sorted(
        completed_scenes.values(),
        key=lambda scene: scene["scene_id"]
    )
# --------------------------------
# 6. Execute
# --------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenes",
        nargs="+",
        type=int,
        default=None
    )

    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    start_time = time.perf_counter()

    data = segment_scenes(
        VIDEO_PATH,
        JSON_PATH,
        args.scenes
    )

    total_processed = sum(
        scene["processed_frames"]
        for scene in data
    )

    total_segmented = sum(
        scene["segmented_frames"]
        for scene in data
    )

    print("\nScene-aware segmentation completed!")

    print(f"Total scenes: {len(data)}")

    print(f"Total processed frames: {total_processed}")

    print(f"Total segmented frames: {total_segmented}")

    print(
        f"Total execution time: "
        f"{time.perf_counter() - start_time:.2f} sec"
    )