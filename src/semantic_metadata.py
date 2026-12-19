import cv2
import json
import os
import time

from collections import Counter


# --------------------------------
# 1. Configuration
# --------------------------------

VIDEO_PATH = "input/test2.mp4"

OUTPUT_DIR = "output/semantic_metadata"

SOURCE_PATHS = {

    "tracking":
        "output/scene_tracks.json",

    "importance":
        "output/scene_importance.json",

    "segmentation":
        "output/scene_segmentation/"
        "segmentation_metadata.json",

    "grounding":
        "output/scene_grounding/"
        "scene_grounding.json",

    "hybrid":
        "output/hybrid_detections.json",

    "classification":
        "output/scene_classification/"
        "scene_classification.json",

    "object_semantics":
        "output/object_semantics/"
        "object_semantics.json",

    "captions":
        "output/scene_captioning/"
        "scene_captions.json"

}


# --------------------------------
# 2. Load JSON metadata
# --------------------------------

def load_json(path):

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"Required metadata missing: {path}"
        )

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def load_all_sources():

    sources = {}

    for name, path in SOURCE_PATHS.items():

        print(f"Loading {name} metadata")

        sources[name] = load_json(path)

    return sources


# --------------------------------
# 3. Get video information
# --------------------------------

def get_video_info():

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():

        raise RuntimeError(
            "Unable to open video"
        )

    try:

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

    finally:

        cap.release()

    if min(fps, total_frames, width, height) <= 0:

        raise ValueError(
            "Invalid video properties"
        )

    return {

        "video_path": VIDEO_PATH,

        "fps": fps,

        "total_frames": total_frames,

        "width": width,

        "height": height,

        "duration": round(
            total_frames / fps,
            4
        )

    }


# --------------------------------
# 4. Build unique dictionary index
# --------------------------------

def build_index(records, key):

    index = {}

    for record in records:

        value = record[key]

        if value in index:

            raise ValueError(
                f"Duplicate {key}: {value}"
            )

        index[value] = record

    return index


# --------------------------------
# 5. Build scene indexes
# --------------------------------

def build_scene_indexes(sources):

    indexes = {}

    for name, data in sources.items():

        if isinstance(data, dict):

            scenes = data["scenes"]

        else:

            scenes = data

        indexes[name] = build_index(
            scenes,
            "scene_id"
        )

    return indexes


# --------------------------------
# 6. Validate source consistency
# --------------------------------

def validate_sources(
    sources,
    indexes,
    video_info
):

    expected_ids = set(
        indexes["tracking"].keys()
    )

    if not expected_ids:

        raise ValueError(
            "No tracking scenes found"
        )

    for name, index in indexes.items():

        if set(index.keys()) != expected_ids:

            raise ValueError(
                f"Scene ID mismatch in {name}"
            )

    # Validate available video paths

    for name, data in sources.items():

        if isinstance(data, dict):

            records = [data] + data["scenes"]

        else:

            records = data

        for record in records:

            path = record.get("video_path")

            if path is not None:

                if (
                    os.path.normcase(
                        os.path.abspath(path)
                    )
                    != os.path.normcase(
                        os.path.abspath(VIDEO_PATH)
                    )
                ):

                    raise ValueError(
                        f"Video path mismatch: {name}"
                    )

    # Validate scene boundaries

    for scene_id in expected_ids:

        reference = indexes["tracking"][scene_id]

        start = reference["start_frame"]

        end = reference["end_frame"]

        if not (
            0 <= start < end
            <= video_info["total_frames"]
        ):

            raise ValueError(
                f"Invalid Scene {scene_id}"
            )

        for name, index in indexes.items():

            scene = index[scene_id]

            if (
                scene["start_frame"] != start
                or scene["end_frame"] != end
            ):

                raise ValueError(
                    f"Boundary mismatch: "
                    f"{name}, Scene {scene_id}"
                )

    # Validate complete video coverage

    ordered_scenes = sorted(

        indexes["tracking"].values(),

        key=lambda scene: scene["start_frame"]

    )

    expected_start = 0

    for scene in ordered_scenes:

        if scene["start_frame"] != expected_start:

            raise ValueError(
                "Scene coverage gap or overlap"
            )

        expected_start = scene["end_frame"]

    if expected_start != video_info["total_frames"]:

        raise ValueError(
            "Incomplete video coverage"
        )

    print("\nSource consistency checks passed!")


# --------------------------------
# 7. Integrate persistent objects
# --------------------------------

def integrate_objects(
    tracking,
    importance,
    semantics
):

    importance_index = build_index(

        importance["important_objects"],

        "object_id"

    )

    semantic_index = build_index(

        semantics["tracks"],

        "object_id"

    )

    tracking_index = build_index(

        tracking["tracks"],

        "object_id"

    )

    if not set(importance_index).issubset(
        tracking_index
    ):

        raise ValueError(
            "Unknown importance object ID"
        )

    if not set(semantic_index).issubset(
        tracking_index
    ):

        raise ValueError(
            "Unknown semantic object ID"
        )

    objects = []

    for object_id, track in (
        tracking_index.items()
    ):

        visual = importance_index.get(
            object_id
        )

        semantic = semantic_index.get(
            object_id
        )

        positions = track["positions"]

        objects.append({

            "object_id": object_id,

            "track_id": track["track_id"],

            "label": track["label"],

            "tracked_frames": len(positions),

            "retained_by_importance_filter":
                visual is not None,

            "visual_importance": (

                visual["importance_score"]

                if visual is not None

                else None

            ),

            "visual_features": (

                visual["features"]

                if visual is not None

                else None

            ),

            "semantic_observation_count": (

                semantic["observation_count"]

                if semantic is not None

                else 0

            ),

            "semantic_query_statistics": (

                semantic["query_statistics"]

                if semantic is not None

                else []

            ),

            "best_matching_query": (

                semantic["best_matching_query"]

                if semantic is not None

                else None

            ),

            "trajectory": positions

        })

    objects.sort(

        key=lambda obj: (

            obj["visual_importance"]

            if obj["visual_importance"] is not None

            else -1

        ),

        reverse=True

    )

    return objects


# --------------------------------
# 8. Integrate sampled frames
# --------------------------------

def integrate_sampled_frames(
    grounding,
    hybrid,
    classification,
    semantics,
    captions
):

    grounding_index = build_index(

        grounding["sampled_frames"],

        "frame_id"

    )

    hybrid_index = build_index(

        hybrid["frames"],

        "frame_id"

    )

    classification_index = build_index(

        classification["frame_predictions"],

        "frame_id"

    )

    semantic_index = build_index(

        semantics["frames"],

        "frame_id"

    )

    caption_index = build_index(

        captions["frame_captions"],

        "frame_id"

    )

    expected_frames = set(grounding_index)

    if not expected_frames:

        raise ValueError(
            "No representative frames found"
        )

    for index in [

        hybrid_index,

        classification_index,

        semantic_index,

        caption_index

    ]:

        if set(index) != expected_frames:

            raise ValueError(
                "Sampled frame ID mismatch"
            )

    results = []

    for frame_id in sorted(expected_frames):

        if not (
            grounding["start_frame"]
            <= frame_id
            < grounding["end_frame"]
        ):

            raise ValueError(
                "Sampled frame outside scene"
            )

        results.append({

            "frame_id": frame_id,

            "grounding_objects":
                grounding_index[frame_id]["objects"],

            "hybrid_objects":
                hybrid_index[frame_id]["objects"],

            "classification":
                classification_index[frame_id],

            "object_semantics":
                semantic_index[frame_id]["objects"],

            "skipped_semantic_objects":
                semantic_index[frame_id]["skipped_objects"],

            "caption":
                caption_index[frame_id]["caption"]

        })

    return results


# --------------------------------
# 9. Integrate segmentation
# --------------------------------

def integrate_segmentation(scene):

    frames = scene["frames"]

    frame_index = build_index(
        frames,
        "frame_id"
    )

    expected_ids = set(range(

        scene["start_frame"],

        scene["end_frame"]

    ))

    if set(frame_index) != expected_ids:

        raise ValueError(
            "Incomplete segmentation metadata"
        )

    status_counts = Counter(

        frame["status"]

        for frame in frames

    )

    segmented = status_counts.get(
        "segmented",
        0
    )

    missing_mask_files = 0

    for frame in frames:

        if frame["status"] == "segmented":

            path = frame.get("mask_path")

            if not path or not os.path.isfile(path):

                missing_mask_files += 1

    if missing_mask_files:

        raise FileNotFoundError(
            f"{missing_mask_files} mask files missing"
        )

    return {

        "segmented_object":
            scene["primary_object"],

        "total_scene_frames":
            len(frames),

        "segmented_frames":
            segmented,

        "mask_availability_percent": round(

            segmented / len(frames) * 100,

            4

        ),

        "status_counts":
            dict(status_counts),

        "frames":
            frames

    }


# --------------------------------
# 10. Integrate individual scene
# --------------------------------

def integrate_scene(
    scene_id,
    indexes,
    video_info
):

    tracking = indexes["tracking"][scene_id]

    importance = indexes["importance"][scene_id]

    grounding = indexes["grounding"][scene_id]

    hybrid = indexes["hybrid"][scene_id]

    classification = indexes[
        "classification"
    ][scene_id]

    semantics = indexes[
        "object_semantics"
    ][scene_id]

    captions = indexes["captions"][scene_id]

    segmentation = indexes[
        "segmentation"
    ][scene_id]

    objects = integrate_objects(

        tracking,

        importance,

        semantics

    )

    sampled_frames = integrate_sampled_frames(

        grounding,

        hybrid,

        classification,

        semantics,

        captions

    )

    segmentation_info = integrate_segmentation(
        segmentation
    )

    start = tracking["start_frame"]

    end = tracking["end_frame"]

    fps = video_info["fps"]

    return {

        "scene_id": scene_id,

        "start_frame": start,

        "end_frame": end,

        "start_time": round(start / fps, 4),

        "end_time": round(end / fps, 4),

        "duration": round(
            (end - start) / fps,
            4
        ),

        "total_frames": end - start,

        "sampled_frame_count":
            len(sampled_frames),

        "primary_object":
            importance["primary_object"],

        "scene_semantics":
            classification["scene_prediction"],

        "captions":
            captions["unique_captions"],

        "open_vocabulary_summary":
            grounding["object_summary"],

        "persistent_objects":
            objects,

        "sampled_frames":
            sampled_frames,

        "segmentation":
            segmentation_info

    }


# --------------------------------
# 11. Generate compact agent context
# --------------------------------

def create_agent_context(unified):

    agent_scenes = []

    for scene in unified["scenes"]:

        objects = []

        for obj in scene["persistent_objects"]:

            objects.append({

                "object_id": obj["object_id"],

                "label": obj["label"],

                "tracked_frames":
                    obj["tracked_frames"],

                "visual_importance":
                    obj["visual_importance"],

                "retained_by_importance_filter":
                    obj["retained_by_importance_filter"],

                "semantic_observation_count":
                    obj["semantic_observation_count"],

                "semantic_scores": [

                    {

                        "query": item["query"],

                        "mean_similarity":
                            item["mean_similarity"]

                    }

                    for item in obj[
                        "semantic_query_statistics"
                    ]

                ]

            })

        prediction = scene["scene_semantics"]

        untracked_objects = []

        for frame in scene["sampled_frames"]:

            for obj in frame["object_semantics"]:

                if obj["track_id"] is None:

                    untracked_objects.append({

                        "frame_id": frame["frame_id"],

                        "object_id": obj["object_id"],

                        "label": obj["label"],

                        "query_scores":
                            obj["query_scores"]

                    })

        agent_scenes.append({

            "scene_id": scene["scene_id"],

            "start_time": scene["start_time"],

            "end_time": scene["end_time"],

            "duration": scene["duration"],

            "primary_object":
                scene["primary_object"],

            "predicted_category":
                prediction["predicted_category"],

            "semantic_consistency_percent":
                prediction[
                    "semantic_consistency_percent"
                ],

            "top_scene_categories":
                prediction["rankings"][:3],

            "captions":
                scene["captions"],

            "objects":
                objects,

            "untracked_observations":
                untracked_objects,

            "segmented_object":
                scene["segmentation"][
                    "segmented_object"
                ],

            "mask_availability_percent":
                scene["segmentation"][
                    "mask_availability_percent"
                ]

        })

    return {

        "schema_version": "1.0",

        "video_info":
            unified["video_info"],

        "semantic_queries":
            unified["semantic_queries"],

        "scenes":
            agent_scenes

    }


# --------------------------------
# 12. Generate integration summary
# --------------------------------

def generate_summary(scenes):

    total_frames = sum(

        scene["total_frames"]

        for scene in scenes

    )

    segmented_frames = sum(

        scene["segmentation"]["segmented_frames"]

        for scene in scenes

    )

    objects = [

        obj

        for scene in scenes

        for obj in scene["persistent_objects"]

    ]

    semantic_tracks = sum(

        obj["semantic_observation_count"] > 0

        for obj in objects

    )

    return {

        "total_scenes":
            len(scenes),

        "total_frames":
            total_frames,

        "sampled_frames": sum(

            scene["sampled_frame_count"]

            for scene in scenes

        ),

        "persistent_tracks":
            len(objects),

        "importance_filtered_tracks": sum(

            obj["retained_by_importance_filter"]

            for obj in objects

        ),

        "tracks_with_semantic_scores":
            semantic_tracks,

        "tracks_without_semantic_scores":
            len(objects) - semantic_tracks,

        "segmented_frames":
            segmented_frames,

        "mask_availability_percent": round(

            segmented_frames / total_frames * 100,

            4

        ),

        "nonempty_frame_captions": sum(

            bool(frame["caption"])

            for scene in scenes

            for frame in scene["sampled_frames"]

        ),

        "metadata_sources":
            len(SOURCE_PATHS),

        "consistency_check": "passed"

    }


# --------------------------------
# 13. Save JSON
# --------------------------------

def save_json(path, data):

    temporary_path = path + ".tmp"

    with open(

        temporary_path,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            data,

            file,

            indent=4,

            ensure_ascii=False,

            allow_nan=False

        )

    os.replace(
        temporary_path,
        path
    )


# --------------------------------
# 14. Main execution
# --------------------------------

if __name__ == "__main__":

    start_time = time.perf_counter()

    sources = load_all_sources()

    video_info = get_video_info()

    indexes = build_scene_indexes(
        sources
    )

    validate_sources(

        sources,

        indexes,

        video_info

    )

    scenes = []

    for scene_id in sorted(
        indexes["tracking"]
    ):

        scene = integrate_scene(

            scene_id,

            indexes,

            video_info

        )

        scenes.append(scene)

        print(

            f"Scene {scene_id} | "

            f"Tracks: "
            f"{len(scene['persistent_objects'])} | "

            f"Samples: "
            f"{scene['sampled_frame_count']} | "

            f"Category: "
            f"{scene['scene_semantics']['predicted_category']}"

        )

    summary = generate_summary(
        scenes
    )

    unified = {

        "schema_version": "1.0",

        "video_info": video_info,

        "source_files": SOURCE_PATHS,

        "semantic_queries":
            sources["object_semantics"]["queries"],

        "summary": summary,

        "scenes": scenes

    }

    agent_context = create_agent_context(
        unified
    )

    os.makedirs(

        OUTPUT_DIR,

        exist_ok=True

    )

    unified_path = os.path.join(

        OUTPUT_DIR,

        "unified_scene_metadata.json"

    )

    agent_path = os.path.join(

        OUTPUT_DIR,

        "agent_context.json"

    )

    save_json(
        unified_path,
        unified
    )

    save_json(
        agent_path,
        agent_context
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    unified_size = os.path.getsize(
        unified_path
    )

    agent_size = os.path.getsize(
        agent_path
    )

    print("\nSEMANTIC INTEGRATION SUMMARY")

    for key, value in summary.items():

        print(f"{key}: {value}")

    print(

        f"\nUnified metadata size: "
        f"{unified_size / 1024:.2f} KiB"

    )

    print(

        f"Agent context size: "
        f"{agent_size / 1024:.2f} KiB"

    )

    print(

        f"Metadata size reduction: "

        f"{(1 - agent_size / unified_size) * 100:.2f}%"

    )

    print(

        f"Integration time: "
        f"{elapsed:.4f} sec"

    )

    print("\nSemantic metadata integration completed!")