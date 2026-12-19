import cv2
import torch
import time
import json
import os
import argparse

from PIL import Image

from caption_model import (
    load_caption_model,
    MODEL_ID,
    DEVICE
)

from clip_embeddings import extract_frame

# --------------------------------
# 1. Configuration
# --------------------------------

VIDEO_PATH = "input/test2.mp4"

FRAME_ID = 255

OUTPUT_DIR = "output/image_captioning"

MAX_NEW_TOKENS = 30

NUM_BEAMS = 1

# --------------------------------
# 2. Generate image caption
# --------------------------------

def generate_caption(
    processor,
    model,
    frame,
    max_new_tokens=MAX_NEW_TOKENS,
    num_beams=NUM_BEAMS
):

    start_time = time.perf_counter()

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    image = Image.fromarray(rgb_frame)

    inputs = processor(
        images=image,
        return_tensors="pt"
    ).to(DEVICE)

    with torch.inference_mode():

        output_ids = model.generate(

            **inputs,

            max_new_tokens=max_new_tokens,

            num_beams=num_beams,

            do_sample=False

        )

    caption = processor.decode(

        output_ids[0],

        skip_special_tokens=True

    ).strip()

    elapsed_time = (
        time.perf_counter() - start_time
    )

    return caption, elapsed_time

# --------------------------------
# 3. Save caption metadata
# --------------------------------

def save_caption(
    frame,
    frame_id,
    caption,
    processing_time,
    num_beams,
    max_new_tokens
):

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    image_path = (
        f"{OUTPUT_DIR}/frame_{frame_id}.jpg"
    )

    if not cv2.imwrite(image_path, frame):

        raise RuntimeError(
            "Unable to save frame"
        )

    metadata = {

        "video_path": VIDEO_PATH,

        "frame_id": frame_id,

        "model_id": MODEL_ID,

        "caption": caption,

        "word_count": len(caption.split()),

        "num_beams": num_beams,

        "max_new_tokens": max_new_tokens,

        "processing_time": round(
            processing_time,
            4
        ),

        "image_path": image_path

    }

    output_path = (
        f"{OUTPUT_DIR}/"
        f"caption_{frame_id}_beams_{num_beams}.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False
        )

    return metadata

# --------------------------------
# 4. Main execution
# --------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--frame",
        type=int,
        default=FRAME_ID
    )

    parser.add_argument(
        "--beams",
        type=int,
        default=NUM_BEAMS
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=MAX_NEW_TOKENS
    )

    args = parser.parse_args()

    if args.beams < 1:

        parser.error(
            "Beam count must be positive"
        )

    if args.max_tokens < 1:

        parser.error(
            "Token limit must be positive"
        )

    processor, model = load_caption_model()

    frame = extract_frame(
        VIDEO_PATH,
        args.frame
    )

    caption, elapsed = generate_caption(

        processor,

        model,

        frame,

        args.max_tokens,

        args.beams

    )

    if not caption:

        raise RuntimeError(
            "Generated caption is empty"
        )

    metadata = save_caption(

        frame,

        args.frame,

        caption,

        elapsed,

        args.beams,

        args.max_tokens

    )

    print("\nIMAGE CAPTIONING RESULTS")

    for key, value in metadata.items():

        print(f"{key}: {value}")

    print("\nImage captioning completed!")