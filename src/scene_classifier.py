import cv2
import json
import os
import time

import numpy as np

from collections import Counter

from clip_model import load_clip_model

from clip_embeddings import (
    generate_image_embeddings,
    generate_text_embeddings,
    validate_embeddings
)

from clip_similarity import (
    calculate_similarity,
    calculate_softmax,
    rank_descriptions
)


# --------------------------------
# 1. Configuration
# --------------------------------

VIDEO_PATH = "input/test2.mp4"

GROUNDING_PATH = (
    "output/scene_grounding/"
    "scene_grounding.json"
)

OUTPUT_DIR = "output/scene_classification"

TEMPERATURE = 0.07

CATEGORIES = {

    "conversation":
        "two people having a conversation",

    "interview":
        "a person giving an interview",

    "presentation":
        "a person speaking to an audience",

    "seated_people":
        "people sitting on a bench",

    "walking":
        "people walking outdoors",

    "sports":
        "a person playing sports",

    "crowd":
        "a crowded public place",

    "landscape":
        "a natural landscape",

    "indoor":
        "an indoor environment",

    "object_closeup":
        "a close-up view of an object"

}


# --------------------------------
# 2. Load scene metadata
# --------------------------------

def load_scene_metadata(json_path):

    with open(json_path, "r") as file:

        scenes = json.load(file)

    if not scenes:

        raise RuntimeError(
            "No scene metadata found"
        )

    return scenes


# --------------------------------
# 3. Extract representative frames
# --------------------------------

def extract_scene_frames(cap, scene):

    frames = []

    frame_ids = []

    for sample in scene["sampled_frames"]:

        frame_id = sample["frame_id"]

        if not (
            scene["start_frame"]
            <= frame_id
            < scene["end_frame"]
        ):

            raise ValueError(
                f"Invalid sampled frame {frame_id}"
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

        frames.append(frame)

        frame_ids.append(frame_id)

    if not frames:

        raise RuntimeError(
            f"No sampled frames in scene "
            f"{scene['scene_id']}"
        )

    return frames, frame_ids


# --------------------------------
# 4. Generate frame classifications
# --------------------------------

def classify_frames(
    image_embeddings,
    text_embeddings,
    frame_ids,
    category_ids,
    prompts
):

    similarity_matrix = calculate_similarity(
        image_embeddings,
        text_embeddings
    )

    probabilities = calculate_softmax(
        similarity_matrix,
        TEMPERATURE
    )

    rankings = rank_descriptions(
        similarity_matrix,
        probabilities,
        prompts
    )

    frame_results = []

    for frame_id, result in zip(
        frame_ids,
        rankings
    ):

        best = result["rankings"][0]

        category_id = category_ids[
            best["prompt_index"]
        ]

        frame_results.append({

            "frame_id": frame_id,

            "predicted_category": category_id,

            "best_description":
                result["best_description"],

            "best_similarity":
                result["best_similarity"],

            "similarity_margin":
                result["similarity_margin"],

            "rankings": result["rankings"]

        })

    return frame_results, similarity_matrix


# --------------------------------
# 5. Aggregate scene predictions
# --------------------------------

def aggregate_scene_predictions(
    similarity_matrix,
    frame_results,
    category_ids,
    prompts
):

    # Mean pooling across frames

    mean_similarities = np.mean(
        similarity_matrix,
        axis=0,
        keepdims=True
    )

    probabilities = calculate_softmax(
        mean_similarities,
        TEMPERATURE
    )

    scene_ranking = rank_descriptions(
        mean_similarities,
        probabilities,
        prompts
    )[0]

    best = scene_ranking["rankings"][0]

    predicted_category = category_ids[
        best["prompt_index"]
    ]

    category_votes = Counter(

        frame["predicted_category"]

        for frame in frame_results

    )

    agreeing_frames = category_votes.get(
        predicted_category,
        0
    )

    consistency = (
        agreeing_frames
        / len(frame_results)
        * 100
    )

    standard_deviations = np.std(
        similarity_matrix,
        axis=0
    )

    rankings = []

    for item in scene_ranking["rankings"]:

        idx = item["prompt_index"]

        rankings.append({

            "rank": item["rank"],

            "category_id": category_ids[idx],

            "description": item["description"],

            "mean_similarity":
                item["cosine_similarity"],

            "similarity_std": round(
                float(standard_deviations[idx]),
                6
            ),

            "relative_probability":
                item["relative_probability"],

            "relative_probability_percent":
                item["relative_probability_percent"]

        })

    return {

        "predicted_category":
            predicted_category,

        "best_description":
            scene_ranking["best_description"],

        "best_similarity":
            scene_ranking["best_similarity"],

        "similarity_margin":
            scene_ranking["similarity_margin"],

        "semantic_consistency_percent":
            round(consistency, 4),

        "category_votes":
            dict(category_votes),

        "rankings": rankings

    }


# --------------------------------
# 6. Classify individual scene
# --------------------------------

def classify_scene(
    cap,
    scene,
    processor,
    model,
    text_embeddings,
    category_ids,
    prompts
):

    start_time = time.perf_counter()

    frames, frame_ids = extract_scene_frames(
        cap,
        scene
    )

    image_embeddings, image_time = (
        generate_image_embeddings(
            processor,
            model,
            frames
        )
    )

    validate_embeddings(
        image_embeddings,
        model.config.projection_dim
    )

    frame_results, similarity_matrix = (
        classify_frames(
            image_embeddings,
            text_embeddings,
            frame_ids,
            category_ids,
            prompts
        )
    )

    scene_prediction = (
        aggregate_scene_predictions(
            similarity_matrix,
            frame_results,
            category_ids,
            prompts
        )
    )

    elapsed_time = (
        time.perf_counter() - start_time
    )

    return {

        "scene_id": scene["scene_id"],

        "start_frame": scene["start_frame"],

        "end_frame": scene["end_frame"],

        "sampled_frame_count":
            len(frame_ids),

        "sampled_frame_ids":
            frame_ids,

        "image_embedding_shape":
            list(image_embeddings.shape),

        "image_embedding_time":
            round(image_time, 4),

        "processing_time":
            round(elapsed_time, 4),

        "scene_prediction":
            scene_prediction,

        "frame_predictions":
            frame_results

    }


# --------------------------------
# 7. Process all scenes
# --------------------------------

def classify_all_scenes():

    scenes = load_scene_metadata(
        GROUNDING_PATH
    )

    category_ids = list(CATEGORIES.keys())

    prompts = list(CATEGORIES.values())

    processor, model = load_clip_model()

    # Generate text embeddings only once

    text_embeddings, text_time = (
        generate_text_embeddings(
            processor,
            model,
            prompts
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

    all_sampled_ids = set()

    try:

        for scene in scenes:

            if not (
                0 <= scene["start_frame"]
                < scene["end_frame"]
                <= total_frames
            ):

                raise ValueError(
                    "Scene boundaries are invalid"
                )

            if (
                os.path.normpath(scene["video_path"])
                != os.path.normpath(VIDEO_PATH)
            ):

                raise ValueError(
                    "Video path mismatch"
                )

            scene_id = scene["scene_id"]

            print(
                f"\nClassifying Scene {scene_id}"
            )

            result = classify_scene(
                cap,
                scene,
                processor,
                model,
                text_embeddings,
                category_ids,
                prompts
            )

            for frame_id in result[
                "sampled_frame_ids"
            ]:

                if frame_id in all_sampled_ids:

                    raise ValueError(
                        f"Duplicate frame {frame_id}"
                    )

                all_sampled_ids.add(frame_id)

            results.append(result)

            prediction = result[
                "scene_prediction"
            ]

            print(
                f"Category: "
                f"{prediction['predicted_category']}"
            )

            print(
                f"Similarity: "
                f"{prediction['best_similarity']}"
            )

            print(
                f"Consistency: "
                f"{prediction['semantic_consistency_percent']}%"
            )

            print(
                f"Processing time: "
                f"{result['processing_time']} sec"
            )

    finally:

        cap.release()

    return results, text_time, total_frames


# --------------------------------
# 8. Generate summary
# --------------------------------

def generate_summary(
    results,
    text_time,
    total_frames
):

    total_samples = sum(

        scene["sampled_frame_count"]

        for scene in results

    )

    scene_processing_time = sum(

        scene["processing_time"]

        for scene in results

    )

    image_embedding_time = sum(

        scene["image_embedding_time"]

        for scene in results

    )

    category_counts = Counter(

        scene["scene_prediction"][
            "predicted_category"
        ]

        for scene in results

    )

    average_consistency = np.mean([

        scene["scene_prediction"][
            "semantic_consistency_percent"
        ]

        for scene in results

    ])

    total_time = (
        scene_processing_time + text_time
    )

    return {

        "total_scenes": len(results),

        "total_video_frames": total_frames,

        "sampled_frames": total_samples,

        "category_count": len(CATEGORIES),

        "category_distribution":
            dict(category_counts),

        "text_embedding_time":
            round(text_time, 4),

        "image_embedding_time":
            round(image_embedding_time, 4),

        "total_processing_time":
            round(total_time, 4),

        "average_frame_latency": round(
            total_time / total_samples,
            4
        ),

        "processing_fps": round(
            total_samples / total_time,
            4
        ),

        "average_scene_consistency": round(
            float(average_consistency),
            4
        ),

        "sampling_percentage": round(
            total_samples / total_frames * 100,
            4
        )

    }


# --------------------------------
# 9. Main execution
# --------------------------------

if __name__ == "__main__":

    results, text_time, total_frames = (
        classify_all_scenes()
    )

    summary = generate_summary(
        results,
        text_time,
        total_frames
    )

    output = {

        "video_path": VIDEO_PATH,

        "model_id":
            "openai/clip-vit-base-patch32",

        "temperature": TEMPERATURE,

        "aggregation_method":
            "mean_similarity",

        "categories": CATEGORIES,

        "summary": summary,

        "scenes": results

    }

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        "scene_classification.json"
    )

    with open(output_path, "w") as file:

        json.dump(
            output,
            file,
            indent=4
        )

    print("\nSCENE CLASSIFICATION SUMMARY")

    for key, value in summary.items():

        print(f"{key}: {value}")

    print(
        f"\nMetadata saved to: {output_path}"
    )

    print(
        "\nScene classification completed!"
    )