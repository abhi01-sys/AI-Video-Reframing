import json
import math
import time

from pathlib import Path
from collections import Counter
from statistics import mean

from src.agent.subject_geometry_analyzer import (
    SubjectGeometryAnalyzer,
    validate_bbox,
    calculate_intersection_area
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

REPORT_PATH = Path(
    "output/single_subject_layout_test.json"
)

ASPECT_RATIOS = {
    "9:16": (9, 16),
    "16:9": (16, 9),
    "1:1": (1, 1),
    "4:5": (4, 5)
}

OUTPUT_RESOLUTIONS = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350)
}

DEFAULT_PADDING = 0.10
EPSILON = 1e-9


# ==========================================
# 2. UTILITY FUNCTIONS
# ==========================================

def clamp(value, minimum, maximum):

    if minimum > maximum:
        raise ValueError("Invalid clamp interval.")

    return max(minimum, min(value, maximum))


def calculate_area(bbox):

    return (
        (bbox[2] - bbox[0])
        * (bbox[3] - bbox[1])
    )


def calculate_containment(subject_bbox, crop_bbox):

    subject_area = calculate_area(subject_bbox)

    if subject_area <= 0:
        raise ValueError("Invalid subject area.")

    intersection = calculate_intersection_area(
        subject_bbox,
        crop_bbox
    )

    return clamp(
        intersection / subject_area,
        0.0,
        1.0
    )


# ==========================================
# 3. SUBJECT PADDING
# ==========================================

def apply_padding(
    bbox,
    padding,
    frame_width,
    frame_height
):

    if not validate_bbox(
        bbox,
        frame_width,
        frame_height
    ):
        raise ValueError("Invalid bounding box.")

    if (
        type(padding) not in (int, float)
        or not math.isfinite(padding)
        or not 0 <= padding <= 1
    ):
        raise ValueError("Invalid padding.")

    x1, y1, x2, y2 = bbox

    width = x2 - x1
    height = y2 - y1

    px = width * padding
    py = height * padding

    return [
        max(0, x1 - px),
        max(0, y1 - py),
        min(frame_width, x2 + px),
        min(frame_height, y2 + py)
    ]


# ==========================================
# 4. INTEGER CROP DIMENSIONS
# ==========================================

def calculate_integer_crop(
    frame_width,
    frame_height,
    aspect_ratio
):

    if aspect_ratio not in ASPECT_RATIOS:
        raise ValueError("Unsupported aspect ratio.")

    if (
        type(frame_width) is not int
        or type(frame_height) is not int
        or frame_width <= 0
        or frame_height <= 0
    ):
        raise ValueError("Invalid source dimensions.")

    ratio_width, ratio_height = (
        ASPECT_RATIOS[aspect_ratio]
    )

    k = min(
        frame_width // ratio_width,
        frame_height // ratio_height
    )

    if k < 1:
        raise ValueError(
            "Source frame is too small."
        )

    return (
        ratio_width * k,
        ratio_height * k
    )


# ==========================================
# 5. SUBJECT CONTAINING CROP
# ==========================================

def find_containing_crop(
    required_bbox,
    subject_bbox,
    frame_width,
    frame_height,
    crop_width,
    crop_height
):

    if not validate_bbox(
        required_bbox,
        frame_width,
        frame_height
    ):
        raise ValueError("Invalid required region.")

    if not validate_bbox(
        subject_bbox,
        frame_width,
        frame_height
    ):
        raise ValueError("Invalid subject region.")

    if (
        type(crop_width) is not int
        or type(crop_height) is not int
        or not 0 < crop_width <= frame_width
        or not 0 < crop_height <= frame_height
    ):
        raise ValueError("Invalid crop dimensions.")

    x1, y1, x2, y2 = required_bbox

    # Valid integer crop-origin intervals.
    # Every origin inside these intervals
    # contains the complete required region.

    min_x = max(
        0,
        math.ceil(x2 - crop_width)
    )

    max_x = min(
        frame_width - crop_width,
        math.floor(x1)
    )

    min_y = max(
        0,
        math.ceil(y2 - crop_height)
    )

    max_y = min(
        frame_height - crop_height,
        math.floor(y1)
    )

    # No valid integer crop position exists.
    if min_x > max_x or min_y > max_y:
        return None

    sx1, sy1, sx2, sy2 = subject_bbox

    center_x = (sx1 + sx2) / 2
    center_y = (sy1 + sy2) / 2

    preferred_x = round(
        center_x - crop_width / 2
    )

    preferred_y = round(
        center_y - crop_height / 2
    )

    crop_x = clamp(
        preferred_x,
        min_x,
        max_x
    )

    crop_y = clamp(
        preferred_y,
        min_y,
        max_y
    )

    return {
        "crop_bbox": [
            crop_x,
            crop_y,
            crop_x + crop_width,
            crop_y + crop_height
        ],

        "crop_width": crop_width,

        "crop_height": crop_height,

        "valid_origin_interval": {
            "x": [min_x, max_x],
            "y": [min_y, max_y]
        },

        "preferred_origin": [
            preferred_x,
            preferred_y
        ],

        "boundary_clamped": (
            crop_x != preferred_x
            or crop_y != preferred_y
        )
    }


# ==========================================
# 6. ADAPTIVE PADDING SEARCH
# ==========================================

def find_adaptive_crop(
    bbox,
    frame_width,
    frame_height,
    aspect_ratio,
    requested_padding
):

    crop_width, crop_height = (
        calculate_integer_crop(
            frame_width,
            frame_height,
            aspect_ratio
        )
    )

    def try_padding(padding):

        padded_bbox = apply_padding(
            bbox,
            padding,
            frame_width,
            frame_height
        )

        crop = find_containing_crop(
            padded_bbox,
            bbox,
            frame_width,
            frame_height,
            crop_width,
            crop_height
        )

        if crop is None:
            return None

        return {
            **crop,
            "applied_padding": padding,
            "padded_bbox": padded_bbox
        }

    # First try requested padding.
    full_padding = try_padding(
        requested_padding
    )

    if full_padding is not None:

        return {
            **full_padding,
            "padding_status": "full_padding"
        }

    # Check whether the raw subject fits.
    zero_padding = try_padding(0.0)

    if zero_padding is None:
        return None

    # Binary search for maximum feasible padding.
    low = 0.0
    high = requested_padding

    best_crop = zero_padding

    for _ in range(24):

        middle = (low + high) / 2

        candidate = try_padding(middle)

        if candidate is not None:

            low = middle
            best_crop = candidate

        else:

            high = middle

    return {
        **best_crop,
        "padding_status": "reduced_padding"
    }


# ==========================================
# 7. FIT-WITH-BLUR FALLBACK
# ==========================================

def build_fit_with_blur(
    frame_width,
    frame_height,
    aspect_ratio
):

    output_width, output_height = (
        OUTPUT_RESOLUTIONS[aspect_ratio]
    )

    # Fit the entire source frame into output.
    scale = min(
        output_width / frame_width,
        output_height / frame_height
    )

    foreground_width = min(
        output_width,
        max(1, round(frame_width * scale))
    )

    foreground_height = min(
        output_height,
        max(1, round(frame_height * scale))
    )

    offset_x = (
        output_width - foreground_width
    ) // 2

    offset_y = (
        output_height - foreground_height
    ) // 2

    return {
        "source_region": [
            0,
            0,
            frame_width,
            frame_height
        ],

        "output_width": output_width,

        "output_height": output_height,

        "foreground_width": foreground_width,

        "foreground_height": foreground_height,

        "foreground_bbox": [
            offset_x,
            offset_y,
            offset_x + foreground_width,
            offset_y + foreground_height
        ],

        "scale_factor": scale,

        "foreground_area_percent": (
            foreground_width
            * foreground_height
            / (output_width * output_height)
            * 100
        ),

        "background_effect": "blur",

        "background_source": "source_frame",

        "background_resize_mode": "cover",

        "foreground_resize_mode": "contain",

        "rendering_verified": False
    }


# ==========================================
# 8. SINGLE FRAME LAYOUT PLANNING
# ==========================================

def plan_frame(
    bbox,
    frame_width,
    frame_height,
    aspect_ratio="9:16",
    requested_padding=DEFAULT_PADDING
):

    if aspect_ratio not in ASPECT_RATIOS:
        raise ValueError("Unsupported aspect ratio.")

    # Validate dimensions even for missing geometry.
    calculate_integer_crop(
        frame_width,
        frame_height,
        aspect_ratio
    )

    if (
        type(requested_padding) not in (int, float)
        or not math.isfinite(requested_padding)
        or not 0 <= requested_padding <= 1
    ):
        raise ValueError("Invalid requested padding.")

    output_width, output_height = (
        OUTPUT_RESOLUTIONS[aspect_ratio]
    )

    result = {
        "aspect_ratio": aspect_ratio,

        "output_resolution": [
            output_width,
            output_height
        ],

        "source_resolution": [
            frame_width,
            frame_height
        ],

        "subject_bbox": bbox,

        "requested_padding": requested_padding,

        "applied_padding": None,

        "padding_status": "not_applicable",

        "layout": "none",

        "plan_status": "insufficient_evidence",

        "crop_bbox": None,

        "crop_width": None,

        "crop_height": None,

        "subject_containment": None,

        "padded_region_containment": None,

        "fallback": None,

        "geometry_verified": False,

        "camera_motion_verified": False,

        "execution_verified": False
    }

    # Never fabricate missing subject geometry.
    if bbox is None:

        result["reason"] = (
            "Subject geometry is missing."
        )

        return result

    if not validate_bbox(
        bbox,
        frame_width,
        frame_height
    ):

        result["reason"] = (
            "Subject bounding box is invalid."
        )

        return result

    crop = find_adaptive_crop(
        bbox,
        frame_width,
        frame_height,
        aspect_ratio,
        requested_padding
    )

    # --------------------------------------
    # CASE A: Full or reduced padding crop
    # --------------------------------------

    if crop is not None:

        containment = calculate_containment(
            bbox,
            crop["crop_bbox"]
        )

        padded_containment = (
            calculate_containment(
                crop["padded_bbox"],
                crop["crop_bbox"]
            )
        )

        if (
            containment < 1 - EPSILON
            or padded_containment < 1 - EPSILON
        ):
            raise RuntimeError(
                "Crop containment verification failed."
            )

        result.update({
            **crop,

            "layout": "single_subject",

            "plan_status": "planned",

            "subject_containment": containment,

            "padded_region_containment":
                padded_containment,

            "geometry_verified": True,

            "reason": (
                "Subject fits with "
                + crop["padding_status"]
                + "."
            )
        })

        return result

    # --------------------------------------
    # CASE B: Subject cannot fit in a crop
    # --------------------------------------

    fallback = build_fit_with_blur(
        frame_width,
        frame_height,
        aspect_ratio
    )

    containment = calculate_containment(
        bbox,
        fallback["source_region"]
    )

    result.update({
        "layout": "fit_with_blur",

        "plan_status": "fallback",

        "subject_containment": containment,

        "fallback": fallback,

        "geometry_verified": True,

        "reason": (
            "Complete subject cannot fit inside "
            "an exact-aspect-ratio integer crop."
        )
    })

    return result


# ==========================================
# 9. SCENE-LEVEL PLANNER
# ==========================================

class SingleSubjectLayoutPlanner:

    def __init__(
        self,
        geometry_analyzer=None,
        requested_padding=DEFAULT_PADDING
    ):

        self.geometry_analyzer = (
            geometry_analyzer
            or SubjectGeometryAnalyzer()
        )

        self.requested_padding = (
            requested_padding
        )

    def plan_scene(
        self,
        scene_id,
        object_id,
        aspect_ratio="9:16"
    ):

        start = time.perf_counter()

        geometry = (
            self.geometry_analyzer.analyze_subjects(
                scene_id,
                [object_id],
                aspect_ratio
            )
        )

        if geometry["geometry_status"] != "analyzed":

            raise ValueError(
                "Scene geometry is incomplete "
                "or unavailable."
            )

        frame_plans = []

        for frame in geometry["frames"]:

            subject = frame[
                "visible_objects"
            ].get(object_id)

            bbox = (
                subject["bbox"]
                if subject is not None
                else None
            )

            plan = plan_frame(
                bbox,
                geometry["source_width"],
                geometry["source_height"],
                aspect_ratio,
                self.requested_padding
            )

            frame_plans.append({
                "frame_id": frame["frame_id"],
                "object_id": object_id,
                **plan
            })

        layouts = Counter(
            frame["layout"]
            for frame in frame_plans
        )

        padding_counts = Counter(
            frame["padding_status"]
            for frame in frame_plans
        )

        observed_frames = geometry[
            "complete_visibility_frames"
        ]

        crop_frames = layouts["single_subject"]

        fallback_frames = layouts["fit_with_blur"]

        missing_frames = layouts["none"]

        preserved_frames = sum(
            frame["subject_containment"] is not None
            and frame["subject_containment"]
                >= 1 - EPSILON
            for frame in frame_plans
        )

        layout_switches = sum(
            previous["layout"] != current["layout"]
            for previous, current in zip(
                frame_plans,
                frame_plans[1:]
            )
        )

        return {
            "scene_id": scene_id,

            "object_id": object_id,

            "aspect_ratio": aspect_ratio,

            "start_frame": geometry["start_frame"],

            "end_frame": geometry["end_frame"],

            "total_scene_frames":
                geometry["total_scene_frames"],

            "observed_frames": observed_frames,

            "crop_frames": crop_frames,

            "fallback_frames": fallback_frames,

            "missing_frames": missing_frames,

            "full_padding_frames":
                padding_counts["full_padding"],

            "reduced_padding_frames":
                padding_counts["reduced_padding"],

            "preserved_frames": preserved_frames,

            "crop_feasibility_percent": (
                crop_frames / observed_frames * 100
                if observed_frames else None
            ),

            "subject_preservation_percent": (
                preserved_frames
                / observed_frames * 100
                if observed_frames else None
            ),

            "preserved_scene_coverage_percent": (
                preserved_frames
                / geometry["total_scene_frames"]
                * 100
            ),

            "theoretical_crop_frames":
                geometry["theoretically_feasible_frames"],

            "layout_switch_count": layout_switches,

            "layout_distribution": dict(layouts),

            "padding_distribution": dict(padding_counts),

            "geometry_analysis_seconds":
                geometry["processing_seconds"],

            "total_processing_seconds":
                time.perf_counter() - start,

            "new_llm_calls": 0,

            "new_vision_inference_calls": 0,

            "camera_motion_verified": False,

            "execution_verified": False,

            "frames": frame_plans
        }


# ==========================================
# 10. FRAME PLAN VALIDATION
# ==========================================

def validate_frame_plan(plan):

    checks = {}

    width, height = plan["source_resolution"]

    output_width, output_height = (
        plan["output_resolution"]
    )

    ratio_width, ratio_height = (
        ASPECT_RATIOS[plan["aspect_ratio"]]
    )

    checks["output_aspect_ratio"] = (
        output_width * ratio_height
        == output_height * ratio_width
    )

    checks["execution_not_verified"] = (
        plan["execution_verified"] is False
    )

    checks["camera_not_verified"] = (
        plan["camera_motion_verified"] is False
    )

    layout = plan["layout"]

    if layout == "single_subject":

        crop = plan["crop_bbox"]

        checks["valid_crop_bbox"] = validate_bbox(
            crop,
            width,
            height
        )

        checks["integer_coordinates"] = all(
            type(value) is int
            for value in crop
        )

        checks["exact_crop_aspect_ratio"] = (
            (crop[2] - crop[0]) * ratio_height
            == (crop[3] - crop[1]) * ratio_width
        )

        checks["crop_dimensions_match"] = (
            crop[2] - crop[0] == plan["crop_width"]
            and crop[3] - crop[1] == plan["crop_height"]
        )

        checks["complete_subject_containment"] = (
            calculate_containment(
                plan["subject_bbox"],
                crop
            ) >= 1 - EPSILON
        )

        checks["complete_padding_containment"] = (
            calculate_containment(
                plan["padded_bbox"],
                crop
            ) >= 1 - EPSILON
        )

        checks["padding_range"] = (
            0 <= plan["applied_padding"]
            <= plan["requested_padding"]
        )

        checks["padding_status_consistent"] = (
            (
                plan["padding_status"] == "full_padding"
                and plan["applied_padding"]
                    == plan["requested_padding"]
            )
            or (
                plan["padding_status"] == "reduced_padding"
                and plan["applied_padding"]
                    < plan["requested_padding"]
            )
        )

        checks["no_fallback"] = (
            plan["fallback"] is None
        )

        checks["geometry_verified"] = (
            plan["geometry_verified"] is True
        )

        checks["planned_status"] = (
            plan["plan_status"] == "planned"
        )

    elif layout == "fit_with_blur":

        fallback = plan["fallback"]

        checks["foreground_inside_output"] = (
            validate_bbox(
                fallback["foreground_bbox"],
                output_width,
                output_height
            )
        )

        checks["source_region_preserved"] = (
            fallback["source_region"]
            == [0, 0, width, height]
        )

        checks["complete_subject_containment"] = (
            calculate_containment(
                plan["subject_bbox"],
                fallback["source_region"]
            ) >= 1 - EPSILON
        )

        checks["background_blur_requested"] = (
            fallback["background_effect"] == "blur"
        )

        checks["no_invalid_crop"] = (
            plan["crop_bbox"] is None
        )

        checks["fallback_status"] = (
            plan["plan_status"] == "fallback"
        )

        checks["geometry_verified"] = (
            plan["geometry_verified"] is True
        )

        checks["fallback_rendering_pending"] = (
            fallback["rendering_verified"] is False
        )

        crop_width, crop_height = (
            calculate_integer_crop(
                width,
                height,
                plan["aspect_ratio"]
            )
        )

        checks["fallback_necessary"] = (
            find_containing_crop(
                plan["subject_bbox"],
                plan["subject_bbox"],
                width,
                height,
                crop_width,
                crop_height
            ) is None
        )

    elif layout == "none":

        checks["insufficient_evidence"] = (
            plan["plan_status"]
            == "insufficient_evidence"
        )

        checks["no_crop_generated"] = (
            plan["crop_bbox"] is None
        )

        checks["no_fallback_generated"] = (
            plan["fallback"] is None
        )

        checks["no_containment_claim"] = (
            plan["subject_containment"] is None
        )

        checks["geometry_not_verified"] = (
            plan["geometry_verified"] is False
        )

    else:

        checks["known_layout"] = False

    return {
        "checks": checks,

        "total_checks": len(checks),

        "passed_checks": sum(checks.values()),

        "passed": all(checks.values())
    }


# ==========================================
# 11. SCENE PLAN VALIDATION
# ==========================================

def validate_scene_plan(result):

    frames = result["frames"]

    frame_validations = [
        validate_frame_plan(frame)
        for frame in frames
    ]

    checks = {
        "frame_count_correct": (
            len(frames)
            == result["total_scene_frames"]
        ),

        "frame_sequence_correct": (
            [frame["frame_id"] for frame in frames]
            == list(range(
                result["start_frame"],
                result["end_frame"]
            ))
        ),

        "frame_partition_correct": (
            result["crop_frames"]
            + result["fallback_frames"]
            + result["missing_frames"]
            == result["total_scene_frames"]
        ),

        "observed_frames_accounted_for": (
            result["crop_frames"]
            + result["fallback_frames"]
            == result["observed_frames"]
        ),

        "padding_partition_correct": (
            result["full_padding_frames"]
            + result["reduced_padding_frames"]
            == result["crop_frames"]
        ),

        "all_observed_subjects_preserved": (
            result["preserved_frames"]
            == result["observed_frames"]
        ),

        "integer_crop_not_more_feasible_than_theory": (
            result["crop_frames"]
            <= result["theoretical_crop_frames"]
        ),

        "no_new_model_inference": (
            result["new_llm_calls"] == 0
            and result["new_vision_inference_calls"] == 0
        ),

        "execution_pending": (
            result["execution_verified"] is False
        )
    }

    total_checks = (
        len(checks)
        + sum(
            item["total_checks"]
            for item in frame_validations
        )
    )

    passed_checks = (
        sum(checks.values())
        + sum(
            item["passed_checks"]
            for item in frame_validations
        )
    )

    return {
        "checks": checks,

        "frame_validations": frame_validations,

        "total_checks": total_checks,

        "passed_checks": passed_checks,

        "passed": total_checks == passed_checks
    }


# ==========================================
# 12. OFFLINE TESTS
# ==========================================

def run_offline_tests():

    results = []

    def record(name, passed):

        results.append({
            "test": name,
            "passed": bool(passed)
        })

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    width = 1920
    height = 1140

    expected_crops = {
        "9:16": (639, 1136),
        "16:9": (1920, 1080),
        "1:1": (1140, 1140),
        "4:5": (912, 1140)
    }

    for ratio, expected in expected_crops.items():

        record(
            f"integer_crop_{ratio}",

            calculate_integer_crop(
                width,
                height,
                ratio
            ) == expected
        )

    cases = [
        (
            "centered_subject",
            [700, 200, 1100, 800],
            "single_subject",
            "full_padding"
        ),
        (
            "left_boundary",
            [0, 200, 300, 800],
            "single_subject",
            "full_padding"
        ),
        (
            "right_boundary",
            [1620, 200, 1920, 800],
            "single_subject",
            "full_padding"
        ),
        (
            "top_boundary",
            [700, 0, 1100, 500],
            "single_subject",
            "full_padding"
        ),
        (
            "bottom_boundary",
            [700, 640, 1100, 1140],
            "single_subject",
            "full_padding"
        ),
        (
            "reduced_padding",
            [600, 200, 1200, 800],
            "single_subject",
            "reduced_padding"
        ),
        (
            "exact_maximum_width",
            [600, 200, 1239, 800],
            "single_subject",
            "reduced_padding"
        ),
        (
            "subject_too_wide",
            [400, 200, 1400, 800],
            "fit_with_blur",
            "not_applicable"
        ),
        (
            "subject_too_tall",
            [700, 0, 1100, 1140],
            "fit_with_blur",
            "not_applicable"
        ),
        (
            "full_source_subject",
            [0, 0, 1920, 1140],
            "fit_with_blur",
            "not_applicable"
        ),
        (
            "missing_subject",
            None,
            "none",
            "not_applicable"
        ),
        (
            "invalid_subject",
            [-10, 0, 300, 500],
            "none",
            "not_applicable"
        ),
        (
            "zero_width_subject",
            [100, 100, 100, 500],
            "none",
            "not_applicable"
        ),
        (
            "fractional_coordinates",
            [600.2, 200.5, 1000.7, 800.1],
            "single_subject",
            "full_padding"
        ),
        (
            "integer_placement_impossible",
            [600.2, 200, 1239.1, 800],
            "fit_with_blur",
            "not_applicable"
        )
    ]

    for name, bbox, layout, padding_status in cases:

        plan = plan_frame(
            bbox,
            width,
            height,
            "9:16"
        )

        validation = validate_frame_plan(plan)

        record(
            name,

            plan["layout"] == layout

            and plan["padding_status"] == padding_status

            and validation["passed"]
        )

    record(
        "full_containment",

        calculate_containment(
            [100, 100, 300, 300],
            [0, 0, 500, 500]
        ) == 1.0
    )

    record(
        "partial_containment",

        calculate_containment(
            [100, 100, 300, 300],
            [100, 100, 200, 300]
        ) == 0.5
    )

    record(
        "no_containment",

        calculate_containment(
            [100, 100, 300, 300],
            [400, 400, 600, 600]
        ) == 0.0
    )

    record(
        "padding_boundary_clipping",

        apply_padding(
            [0, 0, 100, 100],
            0.10,
            width,
            height
        ) == [0, 0, 110, 110]
    )

    # Invalid configuration tests.
    invalid_cases = [
        ("negative_padding", "9:16", -0.1),
        ("excessive_padding", "9:16", 1.5),
        ("invalid_ratio", "2:7", 0.1),
        ("boolean_padding", "9:16", True)
    ]

    for name, ratio, padding in invalid_cases:

        rejected = False

        try:

            plan_frame(
                [100, 100, 300, 500],
                width,
                height,
                ratio,
                padding
            )

        except ValueError:

            rejected = True

        record(name, rejected)

    return results


# ==========================================
# 13. REAL VIDEO BENCHMARK
# ==========================================

def run_real_benchmark(planner):

    subject_cases = [
        (1, "S1_ID2", "person"),
        (2, "S2_ID1", "person"),
        (3, "S3_ID1", "person"),
        (4, "S4_ID1", "person"),
        (5, "S5_ID1", "person"),
        (6, "S6_ID1", "person"),
        (7, "S7_ID2", "person"),
        (5, "S5_ID3", "bench")
    ]

    records = []

    for ratio in ASPECT_RATIOS:

        print(f"\nASPECT RATIO: {ratio}")

        print("-" * 75)

        for scene_id, object_id, label in subject_cases:

            result = planner.plan_scene(
                scene_id,
                object_id,
                ratio
            )

            validation = validate_scene_plan(
                result
            )

            records.append({
                "label": label,

                "scene_id": scene_id,

                "object_id": object_id,

                "aspect_ratio": ratio,

                "analysis": result,

                "validation": validation,

                "passed": validation["passed"]
            })

            print(
                f"Scene {scene_id} | "
                f"{object_id} | "
                f"Crop: {result['crop_frames']} | "
                f"Fallback: {result['fallback_frames']} | "
                f"Missing: {result['missing_frames']} | "
                f"Switches: {result['layout_switch_count']} | "
                f"{'PASS' if validation['passed'] else 'FAIL'}"
            )

    return records


# ==========================================
# 14. ASPECT RATIO SUMMARIES
# ==========================================

def summarize_ratios(records):

    summaries = {}

    for ratio in ASPECT_RATIOS:

        selected = [
            item["analysis"]
            for item in records
            if item["aspect_ratio"] == ratio
        ]

        observed = sum(
            item["observed_frames"]
            for item in selected
        )

        total_frames = sum(
            item["total_scene_frames"]
            for item in selected
        )

        crops = sum(
            item["crop_frames"]
            for item in selected
        )

        fallbacks = sum(
            item["fallback_frames"]
            for item in selected
        )

        preserved = sum(
            item["preserved_frames"]
            for item in selected
        )

        theoretical = sum(
            item["theoretical_crop_frames"]
            for item in selected
        )

        summaries[ratio] = {
            "experiments": len(selected),

            "total_frame_instances": total_frames,

            "observed_frame_instances": observed,

            "integer_crop_frames": crops,

            "theoretical_crop_frames": theoretical,

            "integer_crop_feasibility_loss_frames":
                theoretical - crops,

            "fallback_frames": fallbacks,

            "missing_frames": total_frames - observed,

            "full_padding_frames": sum(
                item["full_padding_frames"]
                for item in selected
            ),

            "reduced_padding_frames": sum(
                item["reduced_padding_frames"]
                for item in selected
            ),

            "preserved_frames": preserved,

            "crop_feasibility_percent": (
                crops / observed * 100
                if observed else None
            ),

            "adaptive_preservation_percent": (
                preserved / observed * 100
                if observed else None
            ),

            "preserved_scene_coverage_percent": (
                preserved / total_frames * 100
            ),

            "total_layout_switches": sum(
                item["layout_switch_count"]
                for item in selected
            )
        }

    return summaries


# ==========================================
# 15. MAIN
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 75)

    print("SINGLE-SUBJECT LAYOUT PLANNING")

    print("=" * 75)

    offline_results = run_offline_tests()

    if not all(
        item["passed"]
        for item in offline_results
    ):
        raise RuntimeError(
            "Offline layout tests failed."
        )

    planner = SingleSubjectLayoutPlanner()

    real_results = run_real_benchmark(
        planner
    )

    ratio_summaries = summarize_ratios(
        real_results
    )

    total_checks = sum(
        item["validation"]["total_checks"]
        for item in real_results
    )

    passed_checks = sum(
        item["validation"]["passed_checks"]
        for item in real_results
    )

    all_passed = (
        all(
            item["passed"]
            for item in offline_results
        )

        and all(
            item["passed"]
            for item in real_results
        )
    )

    summary = {
        "offline_tests": len(offline_results),

        "passed_offline_tests": sum(
            item["passed"]
            for item in offline_results
        ),

        "real_layout_experiments": len(real_results),

        "passed_real_experiments": sum(
            item["passed"]
            for item in real_results
        ),

        "total_validation_checks": total_checks,

        "passed_validation_checks": passed_checks,

        "unique_tracks_analyzed": len(
            planner.geometry_analyzer.geometry_cache
        ),

        "total_frame_instances": sum(
            item["analysis"]["total_scene_frames"]
            for item in real_results
        ),

        "average_scene_planning_ms": mean(
            item["analysis"]["total_processing_seconds"]
            * 1000
            for item in real_results
        ),

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "layout_planning_passed": all_passed,

        "camera_motion_verified": False,

        "execution_verified": False,

        "total_benchmark_seconds":
            time.perf_counter() - start
    }

    report = {
        "schema_version": "1.0",

        "phase": "9.7.3",

        "configuration": {
            "requested_padding": DEFAULT_PADDING,

            "minimum_padding": 0.0,

            "padding_search_iterations": 24,

            "required_subject_containment": 1.0,

            "aspect_ratios": ASPECT_RATIOS,

            "output_resolutions": OUTPUT_RESOLUTIONS
        },

        "summary": summary,

        "aspect_ratio_summaries": ratio_summaries,

        "offline_tests": offline_results,

        "real_layout_results": real_results,

        "limitations": [
            "Geometry uses predicted bounding boxes.",

            "Maximum integer crop size is used.",

            "Padding is clipped at source boundaries.",

            "Padding parameters are heuristic.",

            "Fallback preserves the entire source frame.",

            "Foreground resize dimensions are rounded.",

            "Frame-level layout switches are not stabilized.",

            "Missing observations are not interpolated.",

            "Camera motion is not optimized.",

            "User-intent and layout-schema integration is pending.",

            "No actual video rendering is performed."
        ]
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.write_text(
        json.dumps(
            report,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 75)

    print("SINGLE-SUBJECT LAYOUT SUMMARY")

    print("=" * 75)

    print(json.dumps(summary, indent=4))

    print("\nASPECT RATIO SUMMARIES")

    print(json.dumps(ratio_summaries, indent=4))

    print(f"\nReport saved: {REPORT_PATH}")

    if not all_passed:
        raise SystemExit(1)

    return report


if __name__ == "__main__":

    main()