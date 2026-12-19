import cv2
import json
import os
import time
import argparse

from collections import Counter

from scene_detector import detect_scenes

from grounding_model import load_grounding_model

from grounding_detector import (
    detect_objects,
    visualize_detections
)

from multi_prompt_detector import prepare_prompt


# --------------------------------
# 1. Configuration
# --------------------------------

VIDEO_PATH = "input/test2.mp4"

OUTPUT_DIR = "output/scene_grounding"

SAMPLES_PER_SCENE = 3

DEFAULT_PROMPTS = [
    "person",
    "bench",
    "backpack",
    "sports ball",
    "chair",
    "mobile phone",
    "microphone"
]


# --------------------------------
# 2. Representative frame selection
# --------------------------------

def select_frames(start_frame, end_frame, samples):

    if samples <= 0:
        raise ValueError("Samples must be positive")

    duration = end_frame - start_frame

    if duration <= 0:
        return []

    selected_frames = []

    for i in range(1, samples + 1):

        ratio = i / (samples + 1)

        frame_id = start_frame + int(
            (duration - 1) * ratio
        )

        selected_frames.append(frame_id)

    return sorted(set(selected_frames))


# --------------------------------
# 3. Aggregate scene objects
# --------------------------------

def aggregate_objects(sampled_frames):

    object_summary = {}

    total_samples = len(sampled_frames)

    for frame in sampled_frames:

        labels_in_frame = set()

        for obj in frame["objects"]:

            label = obj["label"]

            if label not in object_summary:

                object_summary[label] = {
                    "label": label,
                    "total_detections": 0,
                    "frames_present": 0,
                    "confidence_sum": 0.0,
                    "max_confidence": 0.0
                }

            data = object_summary[label]

            data["total_detections"] += 1

            data["confidence_sum"] += (
                obj["confidence"]
            )

            data["max_confidence"] = max(
                data["max_confidence"],
                obj["confidence"]
            )

            labels_in_frame.add(label)

        for label in labels_in_frame:

            object_summary[label][
                "frames_present"
            ] += 1

    results = []

    for label, data in object_summary.items():

        avg_confidence = (
            data["confidence_sum"] /
            data["total_detections"]
        )

        presence_score = (
            data["frames_present"] /
            max(total_samples, 1)
        )

        results.append({

            "label": label,

            "total_detections":
                data["total_detections"],

            "frames_present":
                data["frames_present"],

            "presence_score":
                round(presence_score, 4),

            "average_confidence":
                round(avg_confidence, 4),

            "max_confidence":
                data["max_confidence"]

        })

    results.sort(
        key=lambda obj: (
            obj["presence_score"],
            obj["average_confidence"]
        ),
        reverse=True
    )

    return results


# --------------------------------
# 4. Analyze video scenes
# --------------------------------

def analyze_scenes(
    video_path,
    prompts,
    samples_per_scene,
    selected_scene_ids=None
):

    cleaned_prompts, combined_prompt = (
        prepare_prompt(prompts)
    )

    scenes = detect_scenes(video_path)

    processor, model = load_grounding_model()

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Unable to open video")

    scene_results = []

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    try:

        for i, (start, end) in enumerate(scenes):

            scene_id = i + 1

            if (
                selected_scene_ids is not None
                and scene_id not in selected_scene_ids
            ):
                continue

            start_frame = start.frame_num

            end_frame = end.frame_num

            selected_frames = select_frames(
                start_frame,
                end_frame,
                samples_per_scene
            )

            print(f"\nProcessing Scene {scene_id}")

            print(
                f"Selected frames: {selected_frames}"
            )

            scene_dir = os.path.join(
                OUTPUT_DIR,
                f"scene_{scene_id}"
            )

            os.makedirs(scene_dir, exist_ok=True)

            sampled_frames = []

            total_processing_time = 0.0

            for frame_id in selected_frames:

                cap.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    frame_id
                )

                ret, frame = cap.read()

                if not ret:

                    raise RuntimeError(
                        f"Unable to read frame {frame_id}"
                    )

                detections, processing_time = (
                    detect_objects(
                        processor,
                        model,
                        frame,
                        combined_prompt
                    )
                )

                total_processing_time += (
                    processing_time
                )

                annotated = visualize_detections(
                    frame,
                    detections
                )

                image_path = os.path.join(
                    scene_dir,
                    f"frame_{frame_id:06d}.jpg"
                )

                if not cv2.imwrite(
                    image_path,
                    annotated
                ):
                    raise RuntimeError(
                        "Unable to save annotated image"
                    )

                sampled_frames.append({

                    "frame_id": frame_id,

                    "processing_time": round(
                        processing_time, 4
                    ),

                    "total_detections":
                        len(detections),

                    "image_path":
                        image_path.replace("\\", "/"),

                    "objects": detections

                })

                print(
                    f"Frame {frame_id} | "
                    f"Objects: {len(detections)} | "
                    f"Time: {processing_time:.2f} sec"
                )

            object_summary = aggregate_objects(
                sampled_frames
            )

            scene_results.append({

                "video_path": video_path,

                "scene_id": scene_id,

                "start_frame": start_frame,

                "end_frame": end_frame,

                "requested_prompts":
                    cleaned_prompts,

                "combined_prompt":
                    combined_prompt,

                "sampled_frame_count":
                    len(sampled_frames),

                "processing_time": round(
                    total_processing_time, 4
                ),

                "unique_detected_labels":
                    len(object_summary),

                "object_summary":
                    object_summary,

                "sampled_frames":
                    sampled_frames

            })

            print(
                f"Scene {scene_id} completed!"
            )

    finally:

        cap.release()

    return scene_results


# --------------------------------
# 5. Main execution
# --------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--samples",
        type=int,
        default=SAMPLES_PER_SCENE
    )

    parser.add_argument(
        "--scenes",
        nargs="+",
        type=int,
        default=None
    )

    parser.add_argument(
        "--prompts",
        nargs="+",
        default=DEFAULT_PROMPTS
    )

    args = parser.parse_args()

    start_time = time.perf_counter()

    results = analyze_scenes(
        VIDEO_PATH,
        args.prompts,
        args.samples,
        args.scenes
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        "scene_grounding.json"
    )

    with open(output_path, "w") as file:

        json.dump(results, file, indent=4)

    total_samples = sum(
        scene["sampled_frame_count"]
        for scene in results
    )

    total_inference_time = sum(
        scene["processing_time"]
        for scene in results
    )

    elapsed_time = (
        time.perf_counter() - start_time
    )

    print("\nSCENE GROUNDING SUMMARY")

    print(f"Total scenes: {len(results)}")

    print(f"Total sampled frames: {total_samples}")

    print(
        f"Detection processing time: "
        f"{total_inference_time:.2f} sec"
    )

    print(
        f"Total execution time: "
        f"{elapsed_time:.2f} sec"
    )

    if total_samples > 0:

        print(
            f"Average detection latency: "
            f"{total_inference_time / total_samples:.2f} sec"
        )

    print("\nScene grounding completed!")
