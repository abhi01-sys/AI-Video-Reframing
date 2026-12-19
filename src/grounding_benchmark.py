import json
import os
import cv2

from collections import Counter


# --------------------------------
# 1. Configuration
# --------------------------------

VIDEO_PATH = "input/test2.mp4"

GROUNDING_PATH = (
    "output/scene_grounding/scene_grounding.json"
)

HYBRID_PATH = "output/hybrid_detections.json"

OUTPUT_PATH = "output/grounding_benchmark.json"


# --------------------------------
# 2. Utility functions
# --------------------------------

def load_json(path):

    with open(path, "r") as file:

        return json.load(file)


def percentage(numerator, denominator):

    if denominator == 0:
        return 0.0

    return round(
        numerator / denominator * 100,
        4
    )


def safe_divide(numerator, denominator):

    if denominator == 0:
        return 0.0

    return round(
        numerator / denominator,
        4
    )


# --------------------------------
# 3. Video information
# --------------------------------

def get_video_info(video_path):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        raise RuntimeError("Unable to open video")

    fps = cap.get(cv2.CAP_PROP_FPS)

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    cap.release()

    if fps <= 0 or total_frames <= 0:

        raise RuntimeError("Invalid video metadata")

    return {

        "fps": fps,

        "total_frames": total_frames,

        "width": width,

        "height": height,

        "duration": round(total_frames / fps, 4)

    }


# --------------------------------
# 4. Grounding DINO benchmark
# --------------------------------

def benchmark_grounding(scenes, video_info):

    total_samples = 0

    total_time = 0.0

    total_detections = 0

    label_counts = Counter()

    frame_latencies = []

    scene_metrics = []

    for scene in scenes:

        samples = scene["sampled_frames"]

        scene_time = scene["processing_time"]

        scene_detections = sum(
            len(frame["objects"])
            for frame in samples
        )

        total_samples += len(samples)

        total_time += scene_time

        total_detections += scene_detections

        for frame in samples:

            frame_latencies.append(
                frame["processing_time"]
            )

            for obj in frame["objects"]:

                label_counts[obj["label"]] += 1

        scene_metrics.append({

            "scene_id": scene["scene_id"],

            "sampled_frames": len(samples),

            "detections": scene_detections,

            "processing_time": scene_time,

            "average_latency": safe_divide(
                scene_time,
                len(samples)
            ),

            "processing_fps": safe_divide(
                len(samples),
                scene_time
            )

        })

    total_frames = video_info["total_frames"]

    average_latency = safe_divide(
        total_time,
        total_samples
    )

    estimated_dense_time = (
        average_latency * total_frames
    )

    return {

        "total_scenes": len(scenes),

        "sampled_frames": total_samples,

        "total_detections": total_detections,

        "unique_labels": len(label_counts),

        "label_counts": dict(label_counts),

        "total_processing_time":
            round(total_time, 4),

        "average_latency_seconds":
            average_latency,

        "minimum_latency_seconds":
            min(frame_latencies, default=0),

        "maximum_latency_seconds":
            max(frame_latencies, default=0),

        "processing_fps": safe_divide(
            total_samples,
            total_time
        ),

        "sampling_percentage": percentage(
            total_samples,
            total_frames
        ),

        "inference_calls_avoided":
            total_frames - total_samples,

        "inference_reduction_percent":
            percentage(
                total_frames - total_samples,
                total_frames
            ),

        "estimated_dense_processing_seconds":
            round(estimated_dense_time, 4),

        "estimated_call_reduction_factor":
            safe_divide(
                total_frames,
                total_samples
            ),

        "scene_metrics": scene_metrics

    }


# --------------------------------
# 5. Hybrid detection benchmark
# --------------------------------

def benchmark_hybrid(hybrid_data):

    summary = hybrid_data["summary"]

    yolo = summary["yolo_detections"]

    dino = summary["grounding_detections"]

    removed = summary["duplicates_removed"]

    matched = summary["matched_objects"]

    fused = summary["total_fused_objects"]

    yolo_only = summary["yolo_only"]

    dino_only = summary["grounding_only"]

    samples = summary["sampled_frames"]

    fusion_time = summary["fusion_processing_time"]

    dino_after_nms = dino - removed

    expected_fused = (
        yolo + dino - removed - matched
    )

    if (
        fused != expected_fused
        or fused != matched + yolo_only + dino_only
        or yolo != matched + yolo_only
        or dino_after_nms != matched + dino_only
    ):

        raise RuntimeError(
            "Hybrid detection consistency check failed"
        )

    match_ious = []

    for scene in hybrid_data["scenes"]:

        for frame in scene["frames"]:

            for obj in frame["objects"]:

                if obj["source"] == "both":

                    match_ious.append(
                        obj["match_iou"]
                    )

    return {

        "yolo_detections": yolo,

        "grounding_detections": dino,

        "grounding_after_nms": dino_after_nms,

        "duplicates_removed": removed,

        "matched_objects": matched,

        "yolo_only": yolo_only,

        "grounding_only": dino_only,

        "total_fused_objects": fused,

        "yolo_association_rate": percentage(
            matched,
            yolo
        ),

        "grounding_association_rate": percentage(
            matched,
            dino_after_nms
        ),

        "duplicate_suppression_rate": percentage(
            removed,
            dino
        ),

        "additional_detection_percent": percentage(
            fused - yolo,
            yolo
        ),

        "average_match_iou": safe_divide(
            sum(match_ious),
            len(match_ious)
        ),

        "minimum_match_iou":
            min(match_ious, default=None),

        "maximum_match_iou":
            max(match_ious, default=None),

        "fusion_processing_time": fusion_time,

        "average_fusion_latency_ms": safe_divide(
            fusion_time * 1000,
            samples
        ),

        "consistency_check": "passed"

    }


# --------------------------------
# 6. Complete benchmark
# --------------------------------

def run_benchmark():

    video_info = get_video_info(VIDEO_PATH)

    grounding_data = load_json(GROUNDING_PATH)

    hybrid_data = load_json(HYBRID_PATH)

    grounding_frames = {
        (scene["scene_id"], frame["frame_id"])
        for scene in grounding_data
        for frame in scene["sampled_frames"]
    }

    hybrid_frames = {
        (scene["scene_id"], frame["frame_id"])
        for scene in hybrid_data["scenes"]
        for frame in scene["frames"]
    }

    if grounding_frames != hybrid_frames:

        raise RuntimeError(
            "Grounding and hybrid frame IDs mismatch"
        )

    grounding_metrics = benchmark_grounding(
        grounding_data,
        video_info
    )

    hybrid_metrics = benchmark_hybrid(
        hybrid_data
    )

    if (
        grounding_metrics["total_detections"]
        != hybrid_metrics["grounding_detections"]
    ):

        raise RuntimeError(
            "Grounding detection counts mismatch"
        )

    return {

        "video_info": video_info,

        "grounding_benchmark": grounding_metrics,

        "hybrid_benchmark": hybrid_metrics

    }


# --------------------------------
# 7. Execute
# --------------------------------

if __name__ == "__main__":

    benchmark = run_benchmark()

    os.makedirs("output", exist_ok=True)

    with open(OUTPUT_PATH, "w") as file:

        json.dump(
            benchmark,
            file,
            indent=4
        )

    print("\nGROUNDING DINO BENCHMARK")

    for key, value in benchmark[
        "grounding_benchmark"
    ].items():

        if key != "scene_metrics":

            print(f"{key}: {value}")

    print("\nHYBRID DETECTION BENCHMARK")

    for key, value in benchmark[
        "hybrid_benchmark"
    ].items():

        print(f"{key}: {value}")

    print("\nBenchmark completed successfully!")