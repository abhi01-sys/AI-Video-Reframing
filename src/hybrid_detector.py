import json
import os
import time

from collections import Counter


# --------------------------------
# 1. Configuration
# --------------------------------

TRACKS_PATH = "output/scene_tracks.json"

GROUNDING_PATH = (
    "output/scene_grounding/scene_grounding.json"
)

OUTPUT_PATH = "output/hybrid_detections.json"

MATCH_THRESHOLD = 0.50

NMS_THRESHOLD = 0.70


LABEL_ALIASES = {
    "mobile phone": "cell phone",
    "smartphone": "cell phone",
    "man": "person",
    "woman": "person",
    "wooden bench": "bench"
}


# --------------------------------
# 2. Label normalization
# --------------------------------

def normalize_label(label):

    label = " ".join(
        label.lower().strip().split()
    )

    return LABEL_ALIASES.get(label, label)


# --------------------------------
# 3. Intersection over Union
# --------------------------------

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = (
        max(0, x2 - x1) *
        max(0, y2 - y1)
    )

    area1 = (
        max(0, box1[2] - box1[0]) *
        max(0, box1[3] - box1[1])
    )

    area2 = (
        max(0, box2[2] - box2[0]) *
        max(0, box2[3] - box2[1])
    )

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# --------------------------------
# 4. Class-aware NMS
# --------------------------------

def apply_nms(detections):

    candidates = sorted(
        detections,
        key=lambda obj: obj["confidence"],
        reverse=True
    )

    retained = []

    for obj in candidates:

        suppress = False

        for existing in retained:

            if (
                normalize_label(obj["label"])
                != normalize_label(existing["label"])
            ):
                continue

            iou = calculate_iou(
                obj["bbox"],
                existing["bbox"]
            )

            if iou >= NMS_THRESHOLD:

                suppress = True

                break

        if not suppress:

            retained.append(obj)

    return retained


# --------------------------------
# 5. Build YOLO tracking index
# --------------------------------

def build_tracking_index(scenes):

    frame_index = {}

    for scene in scenes:

        scene_id = scene["scene_id"]

        for track in scene["tracks"]:

            for position in track["positions"]:

                key = (
                    scene_id,
                    position["frame_id"]
                )

                if key not in frame_index:

                    frame_index[key] = []

                frame_index[key].append({

                    "object_id": track["object_id"],

                    "track_id": track["track_id"],

                    "label": track["label"],

                    "bbox": position["bbox"],

                    "center": position["center"],

                    "confidence":
                        position["confidence"]

                })

    return frame_index


# --------------------------------
# 6. Create candidate associations
# --------------------------------

def match_detections(yolo_objects, dino_objects):

    candidates = []

    for i, yolo in enumerate(yolo_objects):

        for j, dino in enumerate(dino_objects):

            if (
                normalize_label(yolo["label"])
                != normalize_label(dino["label"])
            ):
                continue

            iou = calculate_iou(
                yolo["bbox"],
                dino["bbox"]
            )

            if iou >= MATCH_THRESHOLD:

                candidates.append(
                    (iou, i, j)
                )

    candidates.sort(reverse=True)

    matched_yolo = set()

    matched_dino = set()

    matches = []

    for iou, i, j in candidates:

        if i in matched_yolo:

            continue

        if j in matched_dino:

            continue

        matches.append((i, j, iou))

        matched_yolo.add(i)

        matched_dino.add(j)

    return matches, matched_yolo, matched_dino


# --------------------------------
# 7. Fuse frame-level detections
# --------------------------------

def fuse_detections(
    yolo_objects,
    dino_objects,
    scene_id,
    frame_id
):

    original_dino_count = len(dino_objects)

    dino_objects = apply_nms(dino_objects)

    matches, matched_yolo, matched_dino = (
        match_detections(
            yolo_objects,
            dino_objects
        )
    )

    fused_objects = []

    # Objects detected by both models

    for i, j, iou in matches:

        yolo = yolo_objects[i]

        dino = dino_objects[j]

        fused_objects.append({

            "object_id": yolo["object_id"],

            "track_id": yolo["track_id"],

            "label":
                normalize_label(yolo["label"]),

            "semantic_label": dino["label"],

            "bbox": yolo["bbox"],

            "grounding_bbox": dino["bbox"],

            "center": yolo["center"],

            "yolo_confidence":
                yolo["confidence"],

            "grounding_confidence":
                dino["confidence"],

            "match_iou": round(iou, 4),

            "source": "both"

        })

    # Objects detected only by YOLO

    for i, obj in enumerate(yolo_objects):

        if i in matched_yolo:

            continue

        fused_objects.append({

            "object_id": obj["object_id"],

            "track_id": obj["track_id"],

            "label":
                normalize_label(obj["label"]),

            "semantic_label": None,

            "bbox": obj["bbox"],

            "grounding_bbox": None,

            "center": obj["center"],

            "yolo_confidence":
                obj["confidence"],

            "grounding_confidence": None,

            "match_iou": None,

            "source": "yolo"

        })

    # Objects detected only by Grounding DINO

    for j, obj in enumerate(dino_objects):

        if j in matched_dino:

            continue

        object_id = (
            f"S{scene_id}_F{frame_id}_D{j + 1}"
        )

        fused_objects.append({

            "object_id": object_id,

            "track_id": None,

            "label":
                normalize_label(obj["label"]),

            "semantic_label": obj["label"],

            "bbox": obj["bbox"],

            "grounding_bbox": obj["bbox"],

            "center": obj["center"],

            "yolo_confidence": None,

            "grounding_confidence":
                obj["confidence"],

            "match_iou": None,

            "source": "grounding_dino"

        })

    source_counts = Counter(
        obj["source"]
        for obj in fused_objects
    )

    return {

        "frame_id": frame_id,

        "yolo_detections":
            len(yolo_objects),

        "grounding_detections":
            original_dino_count,

        "grounding_after_nms":
            len(dino_objects),

        "duplicates_removed":
            original_dino_count - len(dino_objects),

        "matched_objects":
            len(matches),

        "total_fused_objects":
            len(fused_objects),

        "source_counts":
            dict(source_counts),

        "objects": fused_objects

    }


# --------------------------------
# 8. Process all sampled scenes
# --------------------------------

def process_hybrid_detection():

    with open(TRACKS_PATH, "r") as file:

        tracking_scenes = json.load(file)

    with open(GROUNDING_PATH, "r") as file:

        grounding_scenes = json.load(file)

    tracking_index = build_tracking_index(
        tracking_scenes
    )

    tracking_scene_map = {
        scene["scene_id"]: scene
        for scene in tracking_scenes
    }

    hybrid_results = []

    for scene in grounding_scenes:

        scene_id = scene["scene_id"]

        tracking_scene = tracking_scene_map.get(
            scene_id
        )

        if tracking_scene is None:

            raise RuntimeError(
                f"Missing tracking scene {scene_id}"
            )

        if (
            tracking_scene["start_frame"]
            != scene["start_frame"]
            or tracking_scene["end_frame"]
            != scene["end_frame"]
        ):

            raise RuntimeError(
                f"Scene {scene_id} boundaries mismatch"
            )

        print(f"\nProcessing Scene {scene_id}")

        fused_frames = []

        for frame in scene["sampled_frames"]:

            frame_id = frame["frame_id"]

            yolo_objects = tracking_index.get(
                (scene_id, frame_id),
                []
            )

            dino_objects = frame["objects"]

            fused = fuse_detections(
                yolo_objects,
                dino_objects,
                scene_id,
                frame_id
            )

            fused_frames.append(fused)

            print(
                f"Frame {frame_id} | "
                f"YOLO: {fused['yolo_detections']} | "
                f"DINO: {fused['grounding_detections']} | "
                f"Matched: {fused['matched_objects']} | "
                f"Fused: {fused['total_fused_objects']}"
            )

        hybrid_results.append({

            "video_path": scene["video_path"],

            "scene_id": scene_id,

            "start_frame": scene["start_frame"],

            "end_frame": scene["end_frame"],

            "sampled_frame_count":
                len(fused_frames),

            "frames": fused_frames

        })

    return hybrid_results


# --------------------------------
# 9. Generate summary
# --------------------------------

def generate_summary(results):

    summary = {

        "total_scenes": len(results),

        "sampled_frames": 0,

        "yolo_detections": 0,

        "grounding_detections": 0,

        "duplicates_removed": 0,

        "matched_objects": 0,

        "yolo_only": 0,

        "grounding_only": 0,

        "total_fused_objects": 0

    }

    for scene in results:

        for frame in scene["frames"]:

            summary["sampled_frames"] += 1

            for key in [
                "yolo_detections",
                "grounding_detections",
                "duplicates_removed",
                "matched_objects",
                "total_fused_objects"
            ]:

                summary[key] += frame[key]

            counts = frame["source_counts"]

            summary["yolo_only"] += (
                counts.get("yolo", 0)
            )

            summary["grounding_only"] += (
                counts.get("grounding_dino", 0)
            )

    return summary


# --------------------------------
# 10. Execute
# --------------------------------

if __name__ == "__main__":

    start_time = time.perf_counter()

    results = process_hybrid_detection()

    summary = generate_summary(results)

    elapsed_time = (
        time.perf_counter() - start_time
    )

    summary["fusion_processing_time"] = round(
        elapsed_time, 4
    )

    output = {

        "match_threshold": MATCH_THRESHOLD,

        "nms_threshold": NMS_THRESHOLD,

        "summary": summary,

        "scenes": results

    }

    os.makedirs("output", exist_ok=True)

    with open(OUTPUT_PATH, "w") as file:

        json.dump(output, file, indent=4)

    print("\nHYBRID DETECTION SUMMARY")

    for key, value in summary.items():

        print(f"{key}: {value}")

    print("\nHybrid detection completed!")
