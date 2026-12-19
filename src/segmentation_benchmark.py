import json
import os
import cv2
import statistics


# --------------------------------
# 1. Configuration
# --------------------------------

VIDEO_PATH = "input/test2.mp4"

JSON_PATH = (
    "output/scene_segmentation/"
    "segmentation_metadata.json"
)

OUTPUT_PATH = (
    "output/segmentation_benchmark.json"
)


# --------------------------------
# 2. Retrieve video information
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
        raise ValueError("Invalid video metadata")

    return {
        "fps": fps,
        "total_frames": total_frames,
        "width": width,
        "height": height,
        "duration": total_frames / fps
    }


# --------------------------------
# 3. Calculate scene metrics
# --------------------------------

def benchmark_scene(scene):

    processed = scene["processed_frames"]

    segmented = scene["segmented_frames"]

    processing_time = scene["processing_time"]

    coverage_values = [
        frame["coverage"]
        for frame in scene["frames"]
        if frame["status"] == "segmented"
    ]

    latency = (
        processing_time / processed
        if processed > 0 else 0
    )

    throughput = (
        processed / processing_time
        if processing_time > 0 else 0
    )

    availability = (
        segmented / processed * 100
        if processed > 0 else 0
    )

    avg_coverage = (
        statistics.mean(coverage_values)
        if coverage_values else 0
    )

    return {

        "scene_id": scene["scene_id"],

        "total_frames": len(scene["frames"]),

        "processed_frames": processed,

        "segmented_frames": segmented,

        "processing_time": processing_time,

        "latency_seconds": round(latency, 4),

        "processing_fps": round(throughput, 4),

        "mask_availability_percent": round(
            availability, 3
        ),

        "average_coverage_percent": round(
            avg_coverage, 3
        )
    }


# --------------------------------
# 4. Benchmark complete video
# --------------------------------

def benchmark_video(video_path, json_path):

    video_info = get_video_info(video_path)

    with open(json_path, "r") as file:
        scenes = json.load(file)

    frame_ids = [
        frame["frame_id"]
        for scene in scenes
        for frame in scene["frames"]
    ]

    expected_ids = set(
        range(video_info["total_frames"])
    )

    if (
        set(frame_ids) != expected_ids
        or len(frame_ids) != len(expected_ids)
    ):
        raise ValueError(
            "Incomplete or duplicate frame metadata"
        )

    scene_metrics = []

    all_coverage = []

    for scene in scenes:

        metrics = benchmark_scene(scene)

        scene_metrics.append(metrics)

        for frame in scene["frames"]:

            if frame["status"] == "segmented":

                all_coverage.append(
                    frame["coverage"]
                )

        print(
            f"Scene {metrics['scene_id']} | "
            f"FPS: {metrics['processing_fps']} | "
            f"Latency: {metrics['latency_seconds']} sec | "
            f"Mask availability: "
            f"{metrics['mask_availability_percent']}%"
        )

    total_processed = sum(
        s["processed_frames"]
        for s in scene_metrics
    )

    total_segmented = sum(
        s["segmented_frames"]
        for s in scene_metrics
    )

    total_time = sum(
        s["processing_time"]
        for s in scene_metrics
    )

    summary = {

        "video_info": video_info,

        "total_scenes": len(scenes),

        "total_processed_frames": total_processed,

        "total_segmented_frames": total_segmented,

        "total_processing_time": round(
            total_time, 3
        ),

        "average_latency_seconds": round(
            total_time / max(total_processed, 1),
            4
        ),

        "overall_processing_fps": round(
            total_processed / max(total_time, 0.001),
            4
        ),

        "mask_availability_percent": round(
            total_segmented /
            max(total_processed, 1) * 100,
            3
        ),

        "full_video_mask_availability_percent": round(
            total_segmented /
            video_info["total_frames"] * 100,
            3
        ),

        "average_foreground_coverage": round(
            statistics.mean(all_coverage)
            if all_coverage else 0,
            3
        ),

        "real_time_factor": round(
            total_time / video_info["duration"],
            3
        ),

        "scene_metrics": scene_metrics
    }

    return summary


# --------------------------------
# 5. Execute
# --------------------------------

if __name__ == "__main__":

    results = benchmark_video(
        VIDEO_PATH,
        JSON_PATH
    )

    os.makedirs("output", exist_ok=True)

    with open(OUTPUT_PATH, "w") as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("\nBENCHMARK SUMMARY\n")

    for key, value in results.items():

        if key != "scene_metrics":

            print(f"{key}: {value}")

    print("\nBenchmark completed successfully!")