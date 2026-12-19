import cv2
import torch
import torch.nn.functional as F
import numpy as np
import json
import os
import time
import argparse

from PIL import Image

from clip_model import load_clip_model, DEVICE


# --------------------------------
# 1. Configuration
# --------------------------------

VIDEO_PATH = "input/test2.mp4"

FRAME_ID = 255

OUTPUT_DIR = "output/clip_embeddings"

DEFAULT_PROMPTS = [
    "two people having a conversation",
    "a person giving an interview",
    "a person playing sports",
    "people sitting on a bench",
    "a natural landscape"
]


# --------------------------------
# 2. Extract video frame
# --------------------------------

def extract_frame(video_path, frame_id):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Unable to open video")

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if frame_id < 0 or frame_id >= total_frames:

        cap.release()

        raise ValueError("Invalid frame ID")

    cap.set(
        cv2.CAP_PROP_POS_FRAMES,
        frame_id
    )

    ret, frame = cap.read()

    cap.release()

    if not ret:

        raise RuntimeError(
            "Unable to extract frame"
        )

    return frame


# --------------------------------
# 3. Handle model output
# --------------------------------

def get_embedding_tensor(output):

    if isinstance(output, torch.Tensor):

        return output

    pooled = getattr(
        output,
        "pooler_output",
        None
    )

    if isinstance(pooled, torch.Tensor):

        return pooled

    raise TypeError(
        "Unsupported embedding output format"
    )


# --------------------------------
# 4. Generate image embeddings
# --------------------------------

def generate_image_embeddings(
    processor,
    model,
    frames
):

    if not frames:

        raise ValueError("No images provided")

    start_time = time.perf_counter()

    images = []

    for frame in frames:

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(rgb_frame)

        images.append(image)

    inputs = processor(
        images=images,
        return_tensors="pt"
    ).to(DEVICE)

    with torch.inference_mode():

        output = model.get_image_features(
            pixel_values=inputs["pixel_values"]
        )

        embeddings = get_embedding_tensor(
            output
        )

        embeddings = F.normalize(
            embeddings,
            p=2,
            dim=-1
        )

    embeddings = embeddings.cpu().numpy()

    elapsed_time = (
        time.perf_counter() - start_time
    )

    return embeddings, elapsed_time


# --------------------------------
# 5. Generate text embeddings
# --------------------------------

def generate_text_embeddings(
    processor,
    model,
    prompts
):

    if not prompts:

        raise ValueError("No text prompts provided")

    start_time = time.perf_counter()

    inputs = processor(
        text=prompts,
        padding=True,
        truncation=True,
        max_length=77,
        return_tensors="pt"
    ).to(DEVICE)

    with torch.inference_mode():

        output = model.get_text_features(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )

        embeddings = get_embedding_tensor(
            output
        )

        embeddings = F.normalize(
            embeddings,
            p=2,
            dim=-1
        )

    embeddings = embeddings.cpu().numpy()

    elapsed_time = (
        time.perf_counter() - start_time
    )

    return embeddings, elapsed_time


# --------------------------------
# 6. Validate embeddings
# --------------------------------

def validate_embeddings(
    embeddings,
    expected_dimension
):

    if embeddings.ndim != 2:

        raise RuntimeError(
            "Invalid embedding shape"
        )

    if embeddings.shape[1] != expected_dimension:

        raise RuntimeError(
            "Embedding dimension mismatch"
        )

    if not np.isfinite(embeddings).all():

        raise RuntimeError(
            "Embeddings contain invalid values"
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

        raise RuntimeError(
            "Embedding normalization failed"
        )

    return norms


# --------------------------------
# 7. Save embeddings and metadata
# --------------------------------

def save_embeddings(
    frame,
    frame_id,
    prompts,
    image_embeddings,
    text_embeddings,
    image_time,
    text_time
):

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    image_path = os.path.join(
        OUTPUT_DIR,
        "image_embeddings.npy"
    )

    text_path = os.path.join(
        OUTPUT_DIR,
        "text_embeddings.npy"
    )

    np.save(
        image_path,
        image_embeddings
    )

    np.save(
        text_path,
        text_embeddings
    )

    if not cv2.imwrite(
        f"{OUTPUT_DIR}/original_frame.jpg",
        frame
    ):

        raise RuntimeError(
            "Unable to save original frame"
        )

    metadata = {

        "video_path": VIDEO_PATH,

        "frame_id": frame_id,

        "model_id":
            "openai/clip-vit-base-patch32",

        "embedding_dimension":
            int(image_embeddings.shape[1]),

        "image_embedding_shape":
            list(image_embeddings.shape),

        "text_embedding_shape":
            list(text_embeddings.shape),

        "image_embedding_path":
            image_path.replace("\\", "/"),

        "text_embedding_path":
            text_path.replace("\\", "/"),

        "image_processing_time":
            round(image_time, 4),

        "text_processing_time":
            round(text_time, 4),

        "image_embedding_norms":
            np.linalg.norm(
                image_embeddings,
                axis=1
            ).tolist(),

        "text_embedding_norms":
            np.linalg.norm(
                text_embeddings,
                axis=1
            ).tolist(),

        "normalized": True,

        "prompts": [

            {
                "index": i,
                "text": prompt
            }

            for i, prompt in enumerate(prompts)

        ]

    }

    with open(
        f"{OUTPUT_DIR}/embedding_metadata.json",
        "w"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    return metadata


# --------------------------------
# 8. Main execution
# --------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--frame",
        type=int,
        default=FRAME_ID
    )

    parser.add_argument(
        "--prompts",
        nargs="+",
        default=DEFAULT_PROMPTS
    )

    args = parser.parse_args()

    prompts = [
        prompt.strip()
        for prompt in args.prompts
        if prompt.strip()
    ]

    if not prompts:

        parser.error(
            "At least one valid prompt is required"
        )

    processor, model = load_clip_model()

    frame = extract_frame(
        VIDEO_PATH,
        args.frame
    )

    image_embeddings, image_time = (
        generate_image_embeddings(
            processor,
            model,
            [frame]
        )
    )

    text_embeddings, text_time = (
        generate_text_embeddings(
            processor,
            model,
            prompts
        )
    )

    dimension = model.config.projection_dim

    image_norms = validate_embeddings(
        image_embeddings,
        dimension
    )

    text_norms = validate_embeddings(
        text_embeddings,
        dimension
    )

    metadata = save_embeddings(
        frame,
        args.frame,
        prompts,
        image_embeddings,
        text_embeddings,
        image_time,
        text_time
    )

    print("\nEMBEDDING GENERATION RESULTS")

    print(f"Frame ID: {args.frame}")

    print(
        f"Image embedding shape: "
        f"{image_embeddings.shape}"
    )

    print(
        f"Text embedding shape: "
        f"{text_embeddings.shape}"
    )

    print(f"Embedding dimension: {dimension}")

    print(f"Image embedding norms: {image_norms}")

    print(f"Text embedding norms: {text_norms}")

    print(
        f"Image processing time: "
        f"{image_time:.4f} sec"
    )

    print(
        f"Text processing time: "
        f"{text_time:.4f} sec"
    )

    print("\nFirst 10 image embedding values:")

    print(image_embeddings[0][:10])

    print("\nFirst 10 text embedding values:")

    print(text_embeddings[0][:10])

    print("\nAll embedding validation checks passed!")

    print("\nEmbedding generation completed!")