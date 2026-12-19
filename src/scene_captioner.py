import cv2
import json
import os
import time

from caption_model import (
    load_caption_model,
    MODEL_ID
)

from image_captioner import generate_caption

# --------------------------------
# 1. Configuration
# --------------------------------

VIDEO_PATH = "input/test2.mp4"

GROUNDING_PATH = (
    "output/scene_grounding/"
    "scene_grounding.json"
)

OUTPUT_DIR = "output/scene_captioning"

NUM_BEAMS = 1

MAX_NEW_TOKENS = 30

# --------------------------------
# 2. Load scene metadata
# --------------------------------

def load_scenes():

    with open(
        GROUNDING_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        scenes = json.load(file)

    if not scenes:

        raise RuntimeError(
            "No scenes found"
        )

    return scenes

# --------------------------------
# 3. Caption individual scene
# --------------------------------

def caption_scene(
    cap,
    scene,
    processor,
    model
):

    start_time = time.perf_counter()

    frame_captions = []

    seen_frames = set()

    for sample in scene["sampled_frames"]:

        frame_id = sample["frame_id"]

        if frame_id in seen_frames:

            raise ValueError(
                f"Duplicate frame {frame_id}"
            )

        seen_frames.add(frame_id)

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

        caption, elapsed = generate_caption(

            processor,

            model,

            frame,

            MAX_NEW_TOKENS,

            NUM_BEAMS

        )

        frame_captions.append({

            "frame_id": frame_id,

            "caption": caption,

            "word_count": len(
                caption.split()
            ),

            "processing_time": round(
                elapsed,
                4
            ),

            "status": (
                "generated"
                if caption
                else "empty"
            )

        })

        print(
            f"Frame {frame_id} | "
            f"{caption} | "
            f"{elapsed:.4f} sec"
        )

    if not frame_captions:

        raise RuntimeError(
            "No representative frames"
        )

    # Remove exact duplicate captions
    # while preserving their order

    unique_captions = list(dict.fromkeys(

        item["caption"]

        for item in frame_captions

        if item["caption"]

    ))

    elapsed_time = (
        time.perf_counter() - start_time
    )

    return {

        "scene_id": scene["scene_id"],

        "start_frame": scene["start_frame"],

        "end_frame": scene["end_frame"],

        "sampled_frame_count":
            len(frame_captions),

        "unique_caption_count":
            len(unique_captions),

        "unique_captions":
            unique_captions,

        "processing_time": round(
            elapsed_time,
            4
        ),

        "frame_captions":
            frame_captions

    }

# --------------------------------
# 4. Process all scenes
# --------------------------------

def caption_all_scenes():

    scenes = load_scenes()

    processor, model = load_caption_model()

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
                os.path.normpath(
                    scene["video_path"]
                )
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

            print(
                f"\nCaptioning Scene "
                f"{scene['scene_id']}"
            )

            result = caption_scene(

                cap,

                scene,

                processor,

                model

            )

            results.append(result)

    finally:

        cap.release()

    return results

# --------------------------------
# 5. Generate benchmark summary
# --------------------------------

def generate_summary(results):

    captions = [

        item

        for scene in results

        for item in scene["frame_captions"]

    ]

    total_samples = len(captions)

    generated = sum(

        item["status"] == "generated"

        for item in captions

    )

    total_time = sum(

        scene["processing_time"]

        for scene in results

    )

    caption_time = sum(

        item["processing_time"]

        for item in captions

    )

    total_words = sum(

        item["word_count"]

        for item in captions

    )

    return {

        "total_scenes": len(results),

        "sampled_frames": total_samples,

        "generated_captions": generated,

        "empty_captions":
            total_samples - generated,

        "caption_availability_percent": round(

            generated / total_samples * 100,

            4

        ) if total_samples else 0,

        "caption_generation_time": round(
            caption_time,
            4
        ),

        "total_processing_time": round(
            total_time,
            4
        ),

        "average_caption_latency": round(

            caption_time / total_samples,

            4

        ) if total_samples else 0,

        "processing_fps": round(

            total_samples / total_time,

            4

        ) if total_time else 0,

        "average_caption_words": round(

            total_words / generated,

            4

        ) if generated else 0

    }

# --------------------------------
# 6. Main execution
# --------------------------------

if __name__ == "__main__":

    results = caption_all_scenes()

    summary = generate_summary(results)

    output = {

        "video_path": VIDEO_PATH,

        "model_id": MODEL_ID,

        "num_beams": NUM_BEAMS,

        "max_new_tokens": MAX_NEW_TOKENS,

        "summary": summary,

        "scenes": results

    }

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    output_path = (
        f"{OUTPUT_DIR}/scene_captions.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nSCENE CAPTIONING SUMMARY")

    for key, value in summary.items():

        print(f"{key}: {value}")

    print(f"\nMetadata saved to: {output_path}")

    print("\nScene captioning completed!")