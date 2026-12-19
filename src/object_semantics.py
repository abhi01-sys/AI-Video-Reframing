import cv2
import json
import os
import time
import argparse

import numpy as np

from collections import defaultdict

from clip_model import load_clip_model, MODEL_ID

from clip_embeddings import (
    generate_image_embeddings,
    generate_text_embeddings,
    validate_embeddings
)

from clip_similarity import calculate_similarity


# --------------------------------
# 1. Configuration
# --------------------------------

VIDEO_PATH = "input/test2.mp4"

HYBRID_PATH = "output/hybrid_detections.json"

OUTPUT_DIR = "output/object_semantics"

PADDING_RATIO = 0.10

MIN_CROP_SIZE = 16

BATCH_SIZE = 4

DEFAULT_QUERIES = [
    "a person",
    "a person holding a mobile phone",
    "a person sitting on a bench",
    "a person standing",
    "a bench",
    "a chair"
]


# --------------------------------
# 2. Load hybrid metadata
# --------------------------------

def load_hybrid_metadata(path):

    with open(path, "r") as file:

        data = json.load(file)

    if not data["scenes"]:

        raise RuntimeError(
            "No hybrid detection scenes found"
        )

    return data


# --------------------------------
# 3. Expand bounding box
# --------------------------------

def expand_bbox(
    bbox,
    frame_width,
    frame_height,
    padding_ratio=PADDING_RATIO
):

    x1, y1, x2, y2 = bbox

    width = x2 - x1

    height = y2 - y1

    if width <= 0 or height <= 0:

        return None

    pad_x = width * padding_ratio

    pad_y = height * padding_ratio

    x1 = max(
        0,
        int(np.floor(x1 - pad_x))
    )

    y1 = max(
        0,
        int(np.floor(y1 - pad_y))
    )

    x2 = min(
        frame_width,
        int(np.ceil(x2 + pad_x))
    )

    y2 = min(
        frame_height,
        int(np.ceil(y2 + pad_y))
    )

    if (
        x2 - x1 < MIN_CROP_SIZE
        or y2 - y1 < MIN_CROP_SIZE
    ):

        return None

    return [x1, y1, x2, y2]


# --------------------------------
# 4. Extract object crops
# --------------------------------

def extract_object_crops(frame, objects):

    height, width = frame.shape[:2]

    crops = []

    valid_objects = []

    skipped_objects = []

    for obj in objects:

        expanded_bbox = expand_bbox(
            obj["bbox"],
            width,
            height
        )

        if expanded_bbox is None:

            skipped_objects.append({

                "object_id": obj["object_id"],

                "reason": "invalid_or_small_crop"

            })

            continue

        x1, y1, x2, y2 = expanded_bbox

        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:

            skipped_objects.append({

                "object_id": obj["object_id"],

                "reason": "empty_crop"

            })

            continue

        crops.append(crop.copy())

        valid_objects.append({

            **obj,

            "expanded_bbox": expanded_bbox

        })

    return crops, valid_objects, skipped_objects


# --------------------------------
# 5. Generate embeddings in batches
# --------------------------------

def encode_object_crops(
    processor,
    model,
    crops
):

    embedding_batches = []

    total_time = 0.0

    for start in range(
        0,
        len(crops),
        BATCH_SIZE
    ):

        batch = crops[
            start:start + BATCH_SIZE
        ]

        embeddings, elapsed = (
            generate_image_embeddings(
                processor,
                model,
                batch
            )
        )

        validate_embeddings(
            embeddings,
            model.config.projection_dim
        )

        embedding_batches.append(
            embeddings
        )

        total_time += elapsed

    if not embedding_batches:

        return np.empty(
            (0, model.config.projection_dim),
            dtype=np.float32
        ), 0.0

    return (
        np.concatenate(
            embedding_batches,
            axis=0
        ),
        total_time
    )


# --------------------------------
# 6. Calculate object relevance
# --------------------------------

def score_objects(
    objects,
    image_embeddings,
    text_embeddings,
    queries
):

    if len(objects) != len(image_embeddings):

        raise RuntimeError(
            "Object and embedding count mismatch"
        )

    if not objects:

        return []

    similarity_matrix = calculate_similarity(
        image_embeddings,
        text_embeddings
    )

    results = []

    for index, obj in enumerate(objects):

        similarities = similarity_matrix[index]

        ranked_indices = np.argsort(
            -similarities,
            kind="stable"
        )

        query_scores = []

        for rank, query_index in enumerate(
            ranked_indices,
            start=1
        ):

            query_scores.append({

                "rank": rank,

                "query_index":
                    int(query_index),

                "query":
                    queries[query_index],

                "similarity": round(
                    float(
                        similarities[query_index]
                    ),
                    6
                )

            })

        results.append({

            "object_id":
                obj["object_id"],

            "track_id":
                obj["track_id"],

            "label":
                obj["label"],

            "source":
                obj["source"],

            "bbox":
                obj["bbox"],

            "expanded_bbox":
                obj["expanded_bbox"],

            "yolo_confidence":
                obj.get("yolo_confidence"),

            "grounding_confidence":
                obj.get("grounding_confidence"),

            "best_matching_query":
                query_scores[0]["query"],

            "best_similarity":
                query_scores[0]["similarity"],

            "query_scores":
                query_scores

        })

    return results


# --------------------------------
# 7. Rank objects for each query
# --------------------------------

def rank_objects_by_query(
    objects,
    queries
):

    query_rankings = []

    for query_index, query in enumerate(queries):

        candidates = []

        for obj in objects:

            score = next(

                item["similarity"]

                for item in obj["query_scores"]

                if item["query_index"] == query_index

            )

            candidates.append({

                "object_id": obj["object_id"],

                "label": obj["label"],

                "similarity": score

            })

        candidates.sort(
            key=lambda obj: obj["similarity"],
            reverse=True
        )

        query_rankings.append({

            "query_index": query_index,

            "query": query,

            "ranked_objects": candidates

        })

    return query_rankings


# --------------------------------
# 8. Process sampled frame
# --------------------------------

def process_frame(
    frame,
    frame_data,
    processor,
    model,
    text_embeddings,
    queries
):

    start_time = time.perf_counter()

    crops, objects, skipped = (
        extract_object_crops(
            frame,
            frame_data["objects"]
        )
    )

    image_embeddings, embedding_time = (
        encode_object_crops(
            processor,
            model,
            crops
        )
    )

    scored_objects = score_objects(
        objects,
        image_embeddings,
        text_embeddings,
        queries
    )

    query_rankings = rank_objects_by_query(
        scored_objects,
        queries
    )

    elapsed_time = (
        time.perf_counter() - start_time
    )

    return {

        "frame_id": frame_data["frame_id"],

        "input_objects":
            len(frame_data["objects"]),

        "processed_objects":
            len(scored_objects),

        "skipped_objects":
            skipped,

        "image_embedding_time":
            round(embedding_time, 4),

        "processing_time":
            round(elapsed_time, 4),

        "objects":
            scored_objects,

        "query_rankings":
            query_rankings

    }


# --------------------------------
# 9. Aggregate tracked observations
# --------------------------------

def aggregate_tracks(
    frame_results,
    queries
):

    track_observations = defaultdict(list)

    for frame in frame_results:

        for obj in frame["objects"]:

            # DINO-only objects have no
            # persistent tracking identity

            if obj["track_id"] is None:

                continue

            track_observations[
                obj["object_id"]
            ].append({

                "frame_id":
                    frame["frame_id"],

                "object":
                    obj

            })

    track_results = []

    for object_id, observations in (
        track_observations.items()
    ):

        first_object = observations[0]["object"]

        query_statistics = []

        for query_index, query in enumerate(queries):

            scores = []

            for observation in observations:

                for item in observation[
                    "object"
                ]["query_scores"]:

                    if (
                        item["query_index"]
                        == query_index
                    ):

                        scores.append(
                            item["similarity"]
                        )

                        break

            query_statistics.append({

                "query_index": query_index,

                "query": query,

                "mean_similarity": round(
                    float(np.mean(scores)),
                    6
                ),

                "max_similarity": round(
                    float(np.max(scores)),
                    6
                ),

                "similarity_std": round(
                    float(np.std(scores)),
                    6
                )

            })

        query_statistics.sort(

            key=lambda item:
                item["mean_similarity"],

            reverse=True

        )

        track_results.append({

            "object_id": object_id,

            "track_id":
                first_object["track_id"],

            "label":
                first_object["label"],

            "observation_count":
                len(observations),

            "sampled_frame_ids": [

                item["frame_id"]

                for item in observations

            ],

            "best_matching_query":
                query_statistics[0]["query"],

            "best_mean_similarity":
                query_statistics[0][
                    "mean_similarity"
                ],

            "query_statistics":
                query_statistics

        })

    return track_results


# --------------------------------
# 10. Rank persistent tracks
# --------------------------------

def rank_tracks_by_query(tracks, queries):

    results = []

    for query_index, query in enumerate(queries):

        candidates = []

        for track in tracks:

            score = next(

                item["mean_similarity"]

                for item in track["query_statistics"]

                if item["query_index"] == query_index

            )

            candidates.append({

                "object_id": track["object_id"],

                "label": track["label"],

                "observation_count":
                    track["observation_count"],

                "mean_similarity": score

            })

        candidates.sort(

            key=lambda item:
                item["mean_similarity"],

            reverse=True

        )

        results.append({

            "query_index": query_index,

            "query": query,

            "ranked_tracks": candidates

        })

    return results


# --------------------------------
# 11. Process all scenes
# --------------------------------

def analyze_object_semantics(
    queries,
    selected_scenes=None
):

    data = load_hybrid_metadata(
        HYBRID_PATH
    )

    scenes = [

        scene

        for scene in data["scenes"]

        if (
            selected_scenes is None
            or scene["scene_id"] in selected_scenes
        )

    ]

    if not scenes:

        raise ValueError(
            "No matching scenes selected"
        )

    processor, model = load_clip_model()

    text_embeddings, text_time = (
        generate_text_embeddings(
            processor,
            model,
            queries
        )
    )

    validate_embeddings(
        text_embeddings,
        model.config.projection_dim
    )

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():

        raise RuntimeError(
            "Unable to open video"
        )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    results = []

    try:

        for scene in scenes:

            if (
                os.path.normpath(scene["video_path"])
                != os.path.normpath(VIDEO_PATH)
            ):

                raise ValueError(
                    "Video path mismatch"
                )

            if not (
                0 <= scene["start_frame"]
                < scene["end_frame"]
                <= total_frames
            ):

                raise ValueError(
                    "Invalid scene boundaries"
                )

            scene_id = scene["scene_id"]

            print(
                f"\nProcessing Scene {scene_id}"
            )

            frame_results = []

            for frame_data in scene["frames"]:

                frame_id = frame_data["frame_id"]

                if not (
                    scene["start_frame"]
                    <= frame_id
                    < scene["end_frame"]
                ):

                    raise ValueError(
                        "Frame outside scene boundaries"
                    )

                cap.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    frame_id
                )

                ret, frame = cap.read()

                if not ret:

                    raise RuntimeError(
                        f"Unable to read frame {frame_id}"
                    )

                result = process_frame(
                    frame,
                    frame_data,
                    processor,
                    model,
                    text_embeddings,
                    queries
                )

                frame_results.append(result)

                print(

                    f"Frame {frame_id} | "

                    f"Objects: "
                    f"{result['processed_objects']} | "

                    f"Time: "
                    f"{result['processing_time']} sec"

                )

            tracks = aggregate_tracks(
                frame_results,
                queries
            )

            track_rankings = rank_tracks_by_query(
                tracks,
                queries
            )

            results.append({

                "scene_id": scene_id,

                "start_frame":
                    scene["start_frame"],

                "end_frame":
                    scene["end_frame"],

                "sampled_frame_count":
                    len(frame_results),

                "persistent_track_count":
                    len(tracks),

                "frames":
                    frame_results,

                "tracks":
                    tracks,

                "track_query_rankings":
                    track_rankings

            })

    finally:

        cap.release()

    return results, text_time


# --------------------------------
# 12. Generate benchmark summary
# --------------------------------

def generate_summary(results, text_time):

    frames = [

        frame

        for scene in results

        for frame in scene["frames"]

    ]

    total_objects = sum(

        frame["input_objects"]

        for frame in frames

    )

    processed_objects = sum(

        frame["processed_objects"]

        for frame in frames

    )

    skipped_objects = sum(

        len(frame["skipped_objects"])

        for frame in frames

    )

    if (
        processed_objects + skipped_objects
        != total_objects
    ):

        raise RuntimeError(
            "Object count consistency check failed"
        )

    persistent_tracks = sum(

        scene["persistent_track_count"]

        for scene in results

    )

    tracked_observations = sum(

        obj["track_id"] is not None

        for frame in frames

        for obj in frame["objects"]

    )

    image_time = sum(

        frame["image_embedding_time"]

        for frame in frames

    )

    processing_time = sum(

        frame["processing_time"]

        for frame in frames

    ) + text_time

    return {

        "total_scenes":
            len(results),

        "sampled_frames":
            len(frames),

        "input_objects":
            total_objects,

        "processed_objects":
            processed_objects,

        "skipped_objects":
            skipped_objects,

        "persistent_tracks":
            persistent_tracks,

        "tracked_observations":
            tracked_observations,

        "untracked_observations":
            processed_objects - tracked_observations,

        "text_embedding_time":
            round(text_time, 4),

        "image_embedding_time":
            round(image_time, 4),

        "total_processing_time":
            round(processing_time, 4),

        "average_object_latency": round(

            processing_time / processed_objects

            if processed_objects else 0,

            4

        ),

        "objects_per_second": round(

            processed_objects / processing_time

            if processing_time else 0,

            4

        ),

        "consistency_check": "passed"

    }


# --------------------------------
# 13. Main execution
# --------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--queries",

        nargs="+",

        default=DEFAULT_QUERIES

    )

    parser.add_argument(

        "--scenes",

        nargs="+",

        type=int,

        default=None

    )

    args = parser.parse_args()

    queries = list(dict.fromkeys(

        query.strip()

        for query in args.queries

        if query.strip()

    ))

    if not queries:

        parser.error(
            "At least one query is required"
        )

    results, text_time = (
        analyze_object_semantics(
            queries,
            args.scenes
        )
    )

    summary = generate_summary(
        results,
        text_time
    )

    output = {

        "video_path": VIDEO_PATH,

        "model_id": MODEL_ID,

        "padding_ratio": PADDING_RATIO,

        "minimum_crop_size": MIN_CROP_SIZE,

        "batch_size": BATCH_SIZE,

        "queries": queries,

        "summary": summary,

        "scenes": results

    }

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    filename = "object_semantics.json"

    if args.scenes is not None:

        scene_suffix = "_".join(
            map(str, sorted(set(args.scenes)))
        )

        filename = (
            f"object_semantics_scenes_"
            f"{scene_suffix}.json"
        )

    output_path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    with open(output_path, "w") as file:

        json.dump(
            output,
            file,
            indent=4
        )

    print("\nOBJECT SEMANTICS SUMMARY")

    for key, value in summary.items():

        print(f"{key}: {value}")

    print(f"\nMetadata saved to: {output_path}")

    print("\nObject semantic analysis completed!")