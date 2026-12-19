import json
import os
import time
import math

from collections import Counter

from semantic_importance import analyze_scene


# --------------------------------
# 1. Configuration
# --------------------------------

SOURCE_PATHS = {

    "embeddings":
        "output/clip_embeddings/"
        "embedding_metadata.json",

    "classification":
        "output/scene_classification/"
        "scene_classification.json",

    "object_semantics":
        "output/object_semantics/"
        "object_semantics.json",

    "captions":
        "output/scene_captioning/"
        "scene_captions.json",

    "unified":
        "output/semantic_metadata/"
        "unified_scene_metadata.json",

    "agent_context":
        "output/semantic_metadata/"
        "agent_context.json"

}

OUTPUT_PATH = "output/semantic_benchmark.json"

WEIGHTS = [
    i / 10 for i in range(11)
]


# --------------------------------
# 2. Utility functions
# --------------------------------

def load_json(path):

    with open(path, "r", encoding="utf-8") as file:

        return json.load(file)


def safe_divide(numerator, denominator):

    return (
        round(numerator / denominator, 6)
        if denominator else 0
    )


def percentage(numerator, denominator):

    return (
        round(numerator / denominator * 100, 4)
        if denominator else 0
    )


def load_sources():

    return {

        name: load_json(path)

        for name, path in SOURCE_PATHS.items()

    }


# --------------------------------
# 3. Benchmark CLIP embeddings
# --------------------------------

def benchmark_embeddings(data):

    image_count = data[
        "image_embedding_shape"
    ][0]

    text_count = data[
        "text_embedding_shape"
    ][0]

    image_time = data[
        "image_processing_time"
    ]

    text_time = data[
        "text_processing_time"
    ]

    norms = (

        data["image_embedding_norms"]

        + data["text_embedding_norms"]

    )

    normalized = all(

        math.isfinite(norm)

        and abs(norm - 1.0) <= 1e-5

        for norm in norms

    )

    return {

        "model_id": data["model_id"],

        "embedding_dimension":
            data["embedding_dimension"],

        "image_embeddings":
            image_count,

        "text_embeddings":
            text_count,

        "image_processing_time":
            image_time,

        "text_processing_time":
            text_time,

        "average_image_latency":
            safe_divide(
                image_time,
                image_count
            ),

        "amortized_text_latency":
            safe_divide(
                text_time,
                text_count
            ),

        "normalization_check":
            "passed" if normalized else "failed"

    }


# --------------------------------
# 4. Benchmark scene classification
# --------------------------------

def benchmark_classification(data):

    scenes = data["scenes"]

    category_counts = Counter()

    scene_metrics = []

    total_samples = 0

    weighted_consistency = 0.0

    for scene in scenes:

        prediction = scene["scene_prediction"]

        category = prediction[
            "predicted_category"
        ]

        consistency = prediction[
            "semantic_consistency_percent"
        ]

        samples = len(
            scene["frame_predictions"]
        )

        category_counts[category] += 1

        total_samples += samples

        weighted_consistency += (
            consistency * samples
        )

        scene_metrics.append({

            "scene_id":
                scene["scene_id"],

            "predicted_category":
                category,

            "sampled_frames":
                samples,

            "semantic_consistency_percent":
                consistency

        })

    return {

        "total_scenes":
            len(scenes),

        "sampled_frames":
            total_samples,

        "unique_scene_categories":
            len(category_counts),

        "category_counts":
            dict(category_counts),

        "average_semantic_consistency":
            safe_divide(

                weighted_consistency,

                total_samples

            ),

        "scene_metrics":
            scene_metrics

    }


# --------------------------------
# 5. Benchmark object semantics
# --------------------------------

def benchmark_object_semantics(data):

    summary = data["summary"]

    input_objects = summary[
        "input_objects"
    ]

    processed = summary[
        "processed_objects"
    ]

    skipped = summary[
        "skipped_objects"
    ]

    if processed + skipped != input_objects:

        raise ValueError(
            "Object count mismatch"
        )

    return {

        **summary,

        "object_processing_success_percent":
            percentage(
                processed,
                input_objects
            ),

        "semantic_queries":
            len(data["queries"]),

        "total_similarity_comparisons":
            processed * len(data["queries"])

    }


# --------------------------------
# 6. Benchmark BLIP captioning
# --------------------------------

def benchmark_captioning(data):

    summary = data["summary"]

    sampled = summary["sampled_frames"]

    generated = summary[
        "generated_captions"
    ]

    empty = summary["empty_captions"]

    if generated + empty != sampled:

        raise ValueError(
            "Caption count mismatch"
        )

    scene_metrics = []

    for scene in data["scenes"]:

        frame_count = len(
            scene["frame_captions"]
        )

        unique_count = scene[
            "unique_caption_count"
        ]

        scene_metrics.append({

            "scene_id":
                scene["scene_id"],

            "sampled_frames":
                frame_count,

            "unique_captions":
                unique_count,

            "unique_caption_percent":
                percentage(
                    unique_count,
                    frame_count
                ),

            "processing_time":
                scene["processing_time"]

        })

    return {

        **summary,

        "scene_metrics":
            scene_metrics

    }


# --------------------------------
# 7. Benchmark metadata integration
# --------------------------------

def benchmark_metadata(unified):

    detailed_size = os.path.getsize(
        SOURCE_PATHS["unified"]
    )

    compact_size = os.path.getsize(
        SOURCE_PATHS["agent_context"]
    )

    summary = unified["summary"]

    tracks = summary[
        "persistent_tracks"
    ]

    semantic_tracks = summary[
        "tracks_with_semantic_scores"
    ]

    return {

        "total_scenes":
            summary["total_scenes"],

        "total_frames":
            summary["total_frames"],

        "sampled_frames":
            summary["sampled_frames"],

        "persistent_tracks":
            tracks,

        "tracks_with_semantic_scores":
            semantic_tracks,

        "semantic_track_coverage_percent":
            percentage(
                semantic_tracks,
                tracks
            ),

        "unified_metadata_size_kib":
            safe_divide(
                detailed_size,
                1024
            ),

        "agent_context_size_kib":
            safe_divide(
                compact_size,
                1024
            ),

        "metadata_size_reduction_percent":
            percentage(

                detailed_size - compact_size,

                detailed_size

            ),

        "metadata_compression_ratio":
            safe_divide(
                detailed_size,
                compact_size
            )

    }


# --------------------------------
# 8. Evaluate one configuration
# --------------------------------

def evaluate_configuration(
    scenes,
    query,
    weight
):

    start_time = time.perf_counter()

    decisions = []

    for scene in scenes:

        result = analyze_scene(

            scene,

            query,

            weight

        )

        decisions.append({

            "scene_id":
                result["scene_id"],

            "original_primary_object":
                result["original_primary_object"],

            "selected_primary_object":
                result["primary_object"],

            "primary_changed":
                result["primary_changed"],

            "selection_margin":
                result["selection_margin"],

            "candidate_count":
                result["candidate_count"]

        })

    changed = sum(

        item["primary_changed"]

        for item in decisions

    )

    margins = [

        item["selection_margin"]

        for item in decisions

        if item["selection_margin"] is not None

    ]

    elapsed = (
        time.perf_counter() - start_time
    )

    return {

        "query": query,

        "semantic_weight": weight,

        "total_scenes":
            len(decisions),

        "changed_primary_scenes":
            changed,

        "primary_change_percent":
            percentage(
                changed,
                len(decisions)
            ),

        "average_selection_margin":

            safe_divide(
                sum(margins),
                len(margins)
            ) if margins else None,

        "processing_time":
            round(elapsed, 6),

        "decisions":
            decisions

    }


# --------------------------------
# 9. Semantic sensitivity analysis
# --------------------------------

def benchmark_sensitivity(metadata):

    scenes = metadata["scenes"]

    queries = metadata["semantic_queries"]

    if not scenes or not queries:

        raise ValueError(
            "Scenes or queries missing"
        )

    experiments = []

    baseline_passed = True

    start_time = time.perf_counter()

    for query in queries:

        print(f"\nQuery: {query}")

        for weight in WEIGHTS:

            result = evaluate_configuration(

                scenes,

                query,

                weight

            )

            experiments.append(result)

            if weight == 0:

                if result[
                    "changed_primary_scenes"
                ] != 0:

                    baseline_passed = False

            print(

                f"Weight: {weight:.1f} | "

                f"Changed: "
                f"{result['changed_primary_scenes']} | "

                f"Change rate: "
                f"{result['primary_change_percent']:.2f}%"

            )

    elapsed = (
        time.perf_counter() - start_time
    )

    maximum_change = max(

        item["primary_change_percent"]

        for item in experiments

    )

    return {

        "total_queries":
            len(queries),

        "weight_configurations":
            len(WEIGHTS),

        "total_experiments":
            len(experiments),

        "total_scene_decisions":
            len(experiments) * len(scenes),

        "baseline_consistency":

            "passed"
            if baseline_passed
            else "failed",

        "maximum_primary_change_percent":
            maximum_change,

        "total_experiment_time":
            round(elapsed, 6),

        "experiments":
            experiments

    }


# --------------------------------
# 10. Validate sampled frame alignment
# --------------------------------

def validate_alignment(sources):

    def collect_keys(scenes, frame_key):

        keys = [

            (scene["scene_id"], frame["frame_id"])

            for scene in scenes

            for frame in scene[frame_key]

        ]

        if len(keys) != len(set(keys)):

            raise ValueError(
                "Duplicate sampled frame records"
            )

        return set(keys)

    reference = collect_keys(

        sources["unified"]["scenes"],

        "sampled_frames"

    )

    checks = {

        "classification": collect_keys(

            sources["classification"]["scenes"],

            "frame_predictions"

        ),

        "object_semantics": collect_keys(

            sources["object_semantics"]["scenes"],

            "frames"

        ),

        "captions": collect_keys(

            sources["captions"]["scenes"],

            "frame_captions"

        )

    }

    for name, keys in checks.items():

        if keys != reference:

            raise ValueError(
                f"Sampled frame mismatch: {name}"
            )

    return "passed"


# --------------------------------
# 11. Print benchmark results
# --------------------------------

def print_results(report):

    for section, metrics in report.items():

        if not isinstance(metrics, dict):

            continue

        print(f"\n{section.upper()}")

        for key, value in metrics.items():

            if isinstance(value, (list, dict)):

                continue

            print(f"{key}: {value}")


# --------------------------------
# 12. Main execution
# --------------------------------

if __name__ == "__main__":

    start_time = time.perf_counter()

    sources = load_sources()

    alignment = validate_alignment(
        sources
    )

    report = {

        "embedding_benchmark":
            benchmark_embeddings(
                sources["embeddings"]
            ),

        "classification_benchmark":
            benchmark_classification(
                sources["classification"]
            ),

        "object_semantics_benchmark":
            benchmark_object_semantics(
                sources["object_semantics"]
            ),

        "captioning_benchmark":
            benchmark_captioning(
                sources["captions"]
            ),

        "metadata_benchmark":
            benchmark_metadata(
                sources["unified"]
            ),

        "semantic_sensitivity_benchmark":
            benchmark_sensitivity(
                sources["unified"]
            ),

        "sampled_frame_alignment":
            alignment

    }

    report["total_benchmark_time"] = round(

        time.perf_counter() - start_time,

        6

    )

    os.makedirs(
        "output",
        exist_ok=True
    )

    temporary_path = OUTPUT_PATH + ".tmp"

    with open(

        temporary_path,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            report,

            file,

            indent=4,

            ensure_ascii=False,

            allow_nan=False

        )

    os.replace(
        temporary_path,
        OUTPUT_PATH
    )

    print_results(report)

    print(
        f"\nSampled frame alignment: {alignment}"
    )

    print(
        f"Total benchmark time: "
        f"{report['total_benchmark_time']} sec"
    )

    print(f"Report saved: {OUTPUT_PATH}")

    print("\nSemantic benchmarking completed!")