import json
import os
import math
import time
import argparse


# --------------------------------
# 1. Configuration
# --------------------------------

INPUT_PATH = (
    "output/semantic_metadata/"
    "unified_scene_metadata.json"
)

OUTPUT_DIR = "output/semantic_importance"

OUTPUT_PATH = (
    f"{OUTPUT_DIR}/semantic_importance.json"
)

DEFAULT_QUERY = "a person"

DEFAULT_WEIGHT = 0.5

MIN_SIMILARITY_SPREAD = 0.02


# --------------------------------
# 2. Load metadata
# --------------------------------

def load_metadata(path):

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


# --------------------------------
# 3. Find semantic score
# --------------------------------

def get_semantic_score(obj, query):

    for item in obj["semantic_query_statistics"]:

        if item["query"] == query:

            score = float(
                item["mean_similarity"]
            )

            if not math.isfinite(score):
                raise ValueError(
                    "Invalid semantic score"
                )

            return score

    return None


# --------------------------------
# 4. Select eligible candidates
# --------------------------------

def select_candidates(scene, query):

    candidates = []

    for obj in scene["persistent_objects"]:

        if not obj["retained_by_importance_filter"]:
            continue

        visual_score = obj["visual_importance"]

        if visual_score is None:
            continue

        visual_score = float(visual_score)

        if not 0 <= visual_score <= 1:
            raise ValueError(
                "Invalid visual importance"
            )

        candidates.append({

            "object_id": obj["object_id"],

            "track_id": obj["track_id"],

            "label": obj["label"],

            "tracked_frames":
                obj["tracked_frames"],

            "visual_importance":
                visual_score,

            "raw_semantic_score":
                get_semantic_score(obj, query),

            "semantic_observation_count":
                obj["semantic_observation_count"],

            "trajectory":
                obj["trajectory"]

        })

    return candidates


# --------------------------------
# 5. Normalize semantic scores
# --------------------------------

def normalize_semantic_scores(candidates):

    valid_scores = [

        obj["raw_semantic_score"]

        for obj in candidates

        if obj["raw_semantic_score"] is not None

    ]

    if len(valid_scores) < 2:

        for obj in candidates:

            obj["normalized_semantic_score"] = None

        return candidates

    minimum = min(valid_scores)

    maximum = max(valid_scores)

    spread = maximum - minimum

    midpoint = (minimum + maximum) / 2

    denominator = max(
        spread,
        MIN_SIMILARITY_SPREAD
    )

    for obj in candidates:

        raw_score = obj["raw_semantic_score"]

        if raw_score is None:

            obj["normalized_semantic_score"] = None

            continue

        normalized = (
            0.5
            + (raw_score - midpoint) / denominator
        )

        normalized = max(
            0.0,
            min(1.0, normalized)
        )

        obj["normalized_semantic_score"] = normalized

    return candidates


# --------------------------------
# 6. Calculate final importance
# --------------------------------

def calculate_final_importance(
    obj,
    semantic_weight,
    sampled_frame_count
):

    visual = obj["visual_importance"]

    semantic = obj["normalized_semantic_score"]

    observations = obj[
        "semantic_observation_count"
    ]

    reliability = min(

        observations / sampled_frame_count,

        1.0

    ) if sampled_frame_count > 0 else 0.0

    if semantic is None:

        effective_weight = 0.0

        final_score = visual

        scoring_method = "visual_fallback"

    else:

        effective_weight = (
            semantic_weight * reliability
        )

        final_score = (

            (1 - effective_weight) * visual

            + effective_weight * semantic

        )

        scoring_method = (

            "semantic_visual_fusion"

            if effective_weight > 0

            else "visual_only"

        )

    obj["semantic_reliability"] = round(
        reliability,
        6
    )

    obj["effective_semantic_weight"] = round(
        effective_weight,
        6
    )

    obj["final_importance"] = final_score

    obj["scoring_method"] = scoring_method

    return obj


# --------------------------------
# 7. Rank scene objects
# --------------------------------

def rank_scene_objects(
    scene,
    query,
    semantic_weight
):

    candidates = select_candidates(
        scene,
        query
    )

    candidates = normalize_semantic_scores(
        candidates
    )

    for obj in candidates:

        calculate_final_importance(

            obj,

            semantic_weight,

            scene["sampled_frame_count"]

        )

    candidates.sort(

        key=lambda obj: (

            -obj["final_importance"],

            -obj["visual_importance"],

            obj["object_id"]

        )

    )

    for rank, obj in enumerate(
        candidates,
        start=1
    ):

        obj["rank"] = rank

    return candidates


# --------------------------------
# 8. Analyze individual scene
# --------------------------------

def analyze_scene(
    scene,
    query,
    semantic_weight
):

    ranked_objects = rank_scene_objects(

        scene,

        query,

        semantic_weight

    )

    original_primary = scene["primary_object"]

    new_primary = (

        ranked_objects[0]["object_id"]

        if ranked_objects

        else None

    )

    selection_margin = (

        ranked_objects[0]["final_importance"]

        - ranked_objects[1]["final_importance"]

        if len(ranked_objects) >= 2

        else None

    )

    return {

        "scene_id": scene["scene_id"],

        "start_frame": scene["start_frame"],

        "end_frame": scene["end_frame"],

        "original_primary_object":
            original_primary,

        "primary_object":
            new_primary,

        "primary_changed":
            original_primary != new_primary,

        "selection_margin":
            selection_margin,

        "candidate_count":
            len(ranked_objects),

        "semantic_candidate_count": sum(

            obj["raw_semantic_score"] is not None

            for obj in ranked_objects

        ),

        "ranked_objects":
            ranked_objects

    }


# --------------------------------
# 9. Process all scenes
# --------------------------------

def analyze_video(
    metadata,
    query,
    semantic_weight
):

    if not 0 <= semantic_weight <= 1:

        raise ValueError(
            "Semantic weight must be between 0 and 1"
        )

    available_queries = metadata[
        "semantic_queries"
    ]

    if query not in available_queries:

        raise ValueError(

            f"Query not available: {query}\n"

            f"Available queries: {available_queries}"

        )

    results = []

    for scene in metadata["scenes"]:

        result = analyze_scene(

            scene,

            query,

            semantic_weight

        )

        results.append(result)

        print(

            f"Scene {result['scene_id']} | "

            f"Original: "
            f"{result['original_primary_object']} | "

            f"Selected: "
            f"{result['primary_object']} | "

            f"Changed: "
            f"{result['primary_changed']}"

        )

    return results


# --------------------------------
# 10. Generate summary
# --------------------------------

def generate_summary(results):

    total_scenes = len(results)

    changed_scenes = sum(

        scene["primary_changed"]

        for scene in results

    )

    candidates = [

        obj

        for scene in results

        for obj in scene["ranked_objects"]

    ]

    return {

        "total_scenes":
            total_scenes,

        "changed_primary_scenes":
            changed_scenes,

        "unchanged_primary_scenes":
            total_scenes - changed_scenes,

        "primary_change_percent": round(

            changed_scenes / total_scenes * 100,

            4

        ) if total_scenes else 0,

        "total_candidates":
            len(candidates),

        "semantic_fusion_candidates": sum(

            obj["scoring_method"]
            == "semantic_visual_fusion"

            for obj in candidates

        ),

        "visual_fallback_candidates": sum(

            obj["scoring_method"]
            == "visual_fallback"

            for obj in candidates

        ),

        "visual_only_candidates": sum(

            obj["scoring_method"]
            == "visual_only"

            for obj in candidates

        ),

        "scenes_without_candidates": sum(

            scene["candidate_count"] == 0

            for scene in results

        )

    }


# --------------------------------
# 11. Save metadata
# --------------------------------

def save_metadata(output):

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    temporary_path = OUTPUT_PATH + ".tmp"

    with open(

        temporary_path,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            output,

            file,

            indent=4,

            ensure_ascii=False,

            allow_nan=False

        )

    os.replace(
        temporary_path,
        OUTPUT_PATH
    )


# --------------------------------
# 12. Main execution
# --------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--query",

        type=str,

        default=DEFAULT_QUERY

    )

    parser.add_argument(

        "--weight",

        type=float,

        default=DEFAULT_WEIGHT

    )

    args = parser.parse_args()

    start_time = time.perf_counter()

    metadata = load_metadata(INPUT_PATH)

    results = analyze_video(

        metadata,

        args.query,

        args.weight

    )

    summary = generate_summary(results)

    output = {

        "schema_version": "1.0",

        "video_info":
            metadata["video_info"],

        "query":
            args.query,

        "semantic_weight":
            args.weight,

        "minimum_similarity_spread":
            MIN_SIMILARITY_SPREAD,

        "summary":
            summary,

        "scenes":
            results

    }

    save_metadata(output)

    elapsed = (
        time.perf_counter() - start_time
    )

    print("\nSEMANTIC IMPORTANCE SUMMARY")

    for key, value in summary.items():

        print(f"{key}: {value}")

    print(f"\nProcessing time: {elapsed:.4f} sec")

    print(f"Output saved: {OUTPUT_PATH}")

    print("\nSemantic importance integration completed!")