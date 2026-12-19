import json
import os
import time
import argparse

import numpy as np


# --------------------------------
# 1. Configuration
# --------------------------------

METADATA_PATH = (
    "output/clip_embeddings/"
    "embedding_metadata.json"
)

OUTPUT_PATH = (
    "output/clip_embeddings/"
    "image_text_similarity.json"
)

TEMPERATURE = 0.07


# --------------------------------
# 2. Load cached embeddings
# --------------------------------

def load_embeddings(metadata_path):

    with open(metadata_path, "r") as file:

        metadata = json.load(file)

    image_embeddings = np.load(
        metadata["image_embedding_path"],
        allow_pickle=False
    )

    text_embeddings = np.load(
        metadata["text_embedding_path"],
        allow_pickle=False
    )

    prompts = [
        item["text"]
        for item in metadata["prompts"]
    ]

    return (
        image_embeddings,
        text_embeddings,
        prompts,
        metadata
    )


# --------------------------------
# 3. Validate embeddings
# --------------------------------

def validate_embeddings(
    image_embeddings,
    text_embeddings,
    prompts,
    metadata
):

    if (
        image_embeddings.ndim != 2
        or text_embeddings.ndim != 2
    ):

        raise ValueError(
            "Embeddings must be 2D matrices"
        )

    if (
        image_embeddings.shape[0] == 0
        or text_embeddings.shape[0] == 0
    ):

        raise ValueError(
            "Embedding matrices cannot be empty"
        )

    dimension = metadata["embedding_dimension"]

    if (
        image_embeddings.shape[1] != dimension
        or text_embeddings.shape[1] != dimension
    ):

        raise ValueError(
            "Embedding dimension mismatch"
        )

    if len(prompts) != text_embeddings.shape[0]:

        raise ValueError(
            "Prompt and embedding count mismatch"
        )

    if (
        list(image_embeddings.shape)
        != metadata["image_embedding_shape"]
        or list(text_embeddings.shape)
        != metadata["text_embedding_shape"]
    ):

        raise ValueError(
            "Metadata shape mismatch"
        )

    for embeddings in [
        image_embeddings,
        text_embeddings
    ]:

        if not np.isfinite(embeddings).all():

            raise ValueError(
                "Invalid embedding values"
            )

        norms = np.linalg.norm(
            embeddings,
            axis=1
        )

        if not np.allclose(
            norms,
            1.0,
            atol=1e-5
        ):

            raise ValueError(
                "Embeddings are not normalized"
            )


# --------------------------------
# 4. Calculate cosine similarity
# --------------------------------

def calculate_similarity(
    image_embeddings,
    text_embeddings
):

    similarity_matrix = (
        image_embeddings @ text_embeddings.T
    )

    return np.clip(
        similarity_matrix,
        -1.0,
        1.0
    )


# --------------------------------
# 5. Numerically stable softmax
# --------------------------------

def calculate_softmax(
    similarity_matrix,
    temperature
):

    if (
        not np.isfinite(temperature)
        or temperature <= 0
    ):

        raise ValueError(
            "Temperature must be finite and positive"
        )

    logits = (
        similarity_matrix.astype(np.float64)
        / temperature
    )

    logits = logits - np.max(
        logits,
        axis=1,
        keepdims=True
    )

    exp_logits = np.exp(logits)

    probabilities = exp_logits / np.sum(
        exp_logits,
        axis=1,
        keepdims=True
    )

    return probabilities


# --------------------------------
# 6. Rank descriptions
# --------------------------------

def rank_descriptions(
    similarity_matrix,
    probabilities,
    prompts
):

    image_results = []

    for image_index in range(
        similarity_matrix.shape[0]
    ):

        similarities = (
            similarity_matrix[image_index]
        )

        image_probabilities = (
            probabilities[image_index]
        )

        ranked_indices = np.argsort(
            -similarities,
            kind="stable"
        )

        rankings = []

        for rank, prompt_index in enumerate(
            ranked_indices,
            start=1
        ):

            rankings.append({

                "rank": rank,

                "prompt_index":
                    int(prompt_index),

                "description":
                    prompts[prompt_index],

                "cosine_similarity": round(
                    float(similarities[prompt_index]),
                    6
                ),

                "relative_probability": round(
                    float(
                        image_probabilities[prompt_index]
                    ),
                    6
                ),

                "relative_probability_percent": round(
                    float(
                        image_probabilities[prompt_index]
                    ) * 100,
                    4
                )

            })

        best_index = ranked_indices[0]

        similarity_margin = None

        if len(ranked_indices) >= 2:

            similarity_margin = round(
                float(
                    similarities[ranked_indices[0]]
                    - similarities[ranked_indices[1]]
                ),
                6
            )

        image_results.append({

            "image_index": image_index,

            "best_description":
                prompts[best_index],

            "best_similarity": round(
                float(similarities[best_index]),
                6
            ),

            "similarity_margin":
                similarity_margin,

            "rankings": rankings

        })

    return image_results


# --------------------------------
# 7. Execute similarity pipeline
# --------------------------------

def run_similarity(temperature):

    (
        image_embeddings,
        text_embeddings,
        prompts,
        metadata
    ) = load_embeddings(METADATA_PATH)

    validate_embeddings(
        image_embeddings,
        text_embeddings,
        prompts,
        metadata
    )

    start_time = time.perf_counter()

    similarity_matrix = calculate_similarity(
        image_embeddings,
        text_embeddings
    )

    probabilities = calculate_softmax(
        similarity_matrix,
        temperature
    )

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0
    ):

        raise RuntimeError(
            "Softmax validation failed"
        )

    results = rank_descriptions(
        similarity_matrix,
        probabilities,
        prompts
    )

    elapsed_time = (
        time.perf_counter() - start_time
    )

    output = {

        "video_path": metadata["video_path"],

        "frame_id": metadata["frame_id"],

        "model_id": metadata["model_id"],

        "embedding_dimension":
            metadata["embedding_dimension"],

        "temperature": temperature,

        "image_count":
            image_embeddings.shape[0],

        "prompt_count": len(prompts),

        "similarity_matrix_shape":
            list(similarity_matrix.shape),

        "similarity_matrix":
            similarity_matrix.tolist(),

        "probability_matrix":
            probabilities.tolist(),

        "processing_time_ms": round(
            elapsed_time * 1000,
            4
        ),

        "results": results

    }

    os.makedirs(
        os.path.dirname(OUTPUT_PATH),
        exist_ok=True
    )

    with open(OUTPUT_PATH, "w") as file:

        json.dump(
            output,
            file,
            indent=4
        )

    return output


# --------------------------------
# 8. Main execution
# --------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--temperature",
        type=float,
        default=TEMPERATURE
    )

    args = parser.parse_args()

    output = run_similarity(
        args.temperature
    )

    print("\nIMAGE-TEXT SIMILARITY RESULTS")

    print(f"Frame ID: {output['frame_id']}")

    print(
        f"Similarity matrix shape: "
        f"{output['similarity_matrix_shape']}"
    )

    print(
        f"Temperature: "
        f"{output['temperature']}"
    )

    for result in output["results"]:

        print(
            f"\nImage {result['image_index']}"
        )

        for item in result["rankings"]:

            print(
                f"Rank {item['rank']} | "
                f"{item['description']} | "
                f"Similarity: "
                f"{item['cosine_similarity']:.4f} | "
                f"Relative probability: "
                f"{item['relative_probability_percent']:.2f}%"
            )

        print(
            f"\nBest description: "
            f"{result['best_description']}"
        )

        print(
            f"Similarity margin: "
            f"{result['similarity_margin']}"
        )

    print(
        f"\nProcessing time: "
        f"{output['processing_time_ms']} ms"
    )

    print("\nSimilarity validation passed!")

    print("\nImage-text similarity completed!")