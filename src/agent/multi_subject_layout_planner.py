import json
import math
import time

from pathlib import Path
from collections import Counter
from itertools import combinations
from statistics import mean

from src.agent.subject_geometry_analyzer import (
    SubjectGeometryAnalyzer,
    validate_bbox
)

from src.agent.single_subject_layout_planner import (
    ASPECT_RATIOS,
    DEFAULT_PADDING,
    EPSILON,
    calculate_area,
    calculate_containment,
    calculate_integer_crop,
    find_adaptive_crop,
    build_fit_with_blur
)


REPORT_PATH = Path(
    "output/multi_subject_layout_test.json"
)


# ==========================================
# 1. GROUP GEOMETRY
# ==========================================

def calculate_group_bbox(bboxes):

    if not bboxes:
        raise ValueError("No bounding boxes supplied.")

    return [
        min(b[0] for b in bboxes),
        min(b[1] for b in bboxes),
        max(b[2] for b in bboxes),
        max(b[3] for b in bboxes)
    ]


def calculate_center(bbox):

    return [
        (bbox[0] + bbox[2]) / 2,
        (bbox[1] + bbox[3]) / 2
    ]


def calculate_bbox_gap(a, b):

    dx = max(
        0,
        a[0] - b[2],
        b[0] - a[2]
    )

    dy = max(
        0,
        a[1] - b[3],
        b[1] - a[3]
    )

    return math.hypot(dx, dy)


# ==========================================
# 2. EXACT UNION AREA
# ==========================================

def calculate_union_area(bboxes):

    # Sweep across unique horizontal boundaries.
    x_coordinates = sorted({
        x
        for bbox in bboxes
        for x in (bbox[0], bbox[2])
    })

    total_area = 0.0

    for left, right in zip(
        x_coordinates,
        x_coordinates[1:]
    ):

        intervals = []

        for x1, y1, x2, y2 in bboxes:

            if x1 < right and x2 > left:
                intervals.append((y1, y2))

        if not intervals:
            continue

        intervals.sort()

        start, end = intervals[0]

        covered_height = 0.0

        for next_start, next_end in intervals[1:]:

            if next_start <= end:

                end = max(end, next_end)

            else:

                covered_height += end - start

                start = next_start
                end = next_end

        covered_height += end - start

        total_area += (
            (right - left) * covered_height
        )

    return total_area


# ==========================================
# 3. SPATIAL METRICS
# ==========================================

def calculate_group_metrics(
    subjects,
    frame_width,
    frame_height
):

    bboxes = list(subjects.values())

    group_bbox = calculate_group_bbox(bboxes)

    group_area = calculate_area(group_bbox)

    union_area = calculate_union_area(bboxes)

    pairwise_metrics = []

    frame_diagonal = math.hypot(
        frame_width,
        frame_height
    )

    for object_a, object_b in combinations(
        subjects,
        2
    ):

        bbox_a = subjects[object_a]
        bbox_b = subjects[object_b]

        center_a = calculate_center(bbox_a)
        center_b = calculate_center(bbox_b)

        distance = math.dist(
            center_a,
            center_b
        )

        gap = calculate_bbox_gap(
            bbox_a,
            bbox_b
        )

        pairwise_metrics.append({
            "object_a": object_a,
            "object_b": object_b,
            "center_distance": distance,
            "normalized_center_distance":
                distance / frame_diagonal,
            "bbox_gap": gap
        })

    return {
        "group_bbox": group_bbox,

        "group_width":
            group_bbox[2] - group_bbox[0],

        "group_height":
            group_bbox[3] - group_bbox[1],

        "group_area": group_area,

        "subject_union_area": union_area,

        "group_occupancy_percent":
            union_area / group_area * 100,

        "group_frame_area_percent":
            group_area
            / (frame_width * frame_height)
            * 100,

        "pairwise_metrics": pairwise_metrics,

        "maximum_subject_gap": max(
            (
                item["bbox_gap"]
                for item in pairwise_metrics
            ),
            default=0.0
        )
    }


# ==========================================
# 4. INDIVIDUAL SUBJECT CONTAINMENT
# ==========================================

def calculate_group_containment(
    subjects,
    region
):

    containment = {
        object_id: calculate_containment(
            bbox,
            region
        )

        for object_id, bbox in subjects.items()
    }

    return {
        "individual_containment": containment,

        "minimum_containment":
            min(containment.values()),

        "mean_containment":
            mean(containment.values()),

        "all_subjects_preserved": all(
            value >= 1 - EPSILON
            for value in containment.values()
        )
    }


# ==========================================
# 5. FRAME-LEVEL GROUP PLANNING
# ==========================================

def plan_group_frame(
    subjects,
    frame_width,
    frame_height,
    aspect_ratio="9:16",
    requested_padding=DEFAULT_PADDING
):

    if not isinstance(subjects, dict):
        raise ValueError("Subjects must be a dictionary.")

    if len(subjects) < 2:
        raise ValueError(
            "At least two subjects are required."
        )

    if any(
        not isinstance(object_id, str)
        or not object_id.strip()
        for object_id in subjects
    ):
        raise ValueError("Invalid object ID.")

    if (
        type(requested_padding) not in (int, float)
        or not math.isfinite(requested_padding)
        or not 0 <= requested_padding <= 1
    ):
        raise ValueError("Invalid padding.")

    crop_width, crop_height = (
        calculate_integer_crop(
            frame_width,
            frame_height,
            aspect_ratio
        )
    )

    result = {
        "aspect_ratio": aspect_ratio,

        "source_resolution": [
            frame_width,
            frame_height
        ],

        "selected_objects": list(subjects),

        "subject_bboxes": subjects,

        "required_subject_count": len(subjects),

        "requested_padding": requested_padding,

        "applied_padding": None,

        "padding_status": "not_applicable",

        "layout": "none",

        "plan_status": "insufficient_evidence",

        "group_metrics": None,

        "crop_bbox": None,

        "containment": None,

        "fallback": None,

        "split_screen_candidate": False,

        "split_screen_verified": False,

        "geometry_verified": False,

        "execution_verified": False
    }

    missing_objects = [

        object_id

        for object_id, bbox in subjects.items()

        if bbox is None
    ]

    invalid_objects = [

        object_id

        for object_id, bbox in subjects.items()

        if bbox is not None
        and not validate_bbox(
            bbox,
            frame_width,
            frame_height
        )
    ]

    result["missing_objects"] = missing_objects

    result["invalid_objects"] = invalid_objects

    # Do not silently discard a selected subject.
    if missing_objects or invalid_objects:

        result["reason"] = (
            "Complete group geometry is unavailable."
        )

        return result

    metrics = calculate_group_metrics(
        subjects,
        frame_width,
        frame_height
    )

    result["group_metrics"] = metrics

    group_bbox = metrics["group_bbox"]

    # Evaluate a common crop for all subjects.
    crop = find_adaptive_crop(
        group_bbox,
        frame_width,
        frame_height,
        aspect_ratio,
        requested_padding
    )

    # --------------------------------------
    # CASE A: Common group crop
    # --------------------------------------

    if crop is not None:

        containment = calculate_group_containment(
            subjects,
            crop["crop_bbox"]
        )

        if not containment["all_subjects_preserved"]:

            raise RuntimeError(
                "Group containment verification failed."
            )

        result.update({
            **crop,

            "layout": "multi_subject",

            "plan_status": "planned",

            "containment": containment,

            "geometry_verified": True,

            "reason": (
                "All selected subjects fit "
                "inside a common crop."
            )
        })

        return result

    # --------------------------------------
    # CASE B: Alternative composition
    # --------------------------------------

    fallback = build_fit_with_blur(
        frame_width,
        frame_height,
        aspect_ratio
    )

    containment = calculate_group_containment(
        subjects,
        fallback["source_region"]
    )

    result.update({
        "layout": "fit_with_blur",

        "plan_status": "fallback",

        "containment": containment,

        "fallback": fallback,

        "split_screen_candidate": True,

        "geometry_verified": True,

        "reason": (
            "Group cannot fit inside a common "
            "integer crop. Evaluate split-screen "
            "in the next planning stage."
        )
    })

    return result


# ==========================================
# 6. FRAME VALIDATION
# ==========================================

def validate_group_frame(plan):

    width, height = plan["source_resolution"]

    ratio_width, ratio_height = (
        ASPECT_RATIOS[plan["aspect_ratio"]]
    )

    subjects = plan["subject_bboxes"]

    checks = {
        "minimum_subject_count":
            len(subjects) >= 2,

        "subject_count_consistent":
            len(subjects)
            == plan["required_subject_count"],

        "selected_ids_preserved":
            list(subjects)
            == plan["selected_objects"],

        "execution_pending":
            plan["execution_verified"] is False,

        "split_screen_not_verified":
            plan["split_screen_verified"] is False
    }

    layout = plan["layout"]

    if layout == "none":

        checks.update({
            "missing_or_invalid_evidence": bool(
                plan["missing_objects"]
                or plan["invalid_objects"]
            ),

            "no_crop":
                plan["crop_bbox"] is None,

            "no_fallback":
                plan["fallback"] is None,

            "no_containment_claim":
                plan["containment"] is None,

            "geometry_not_verified":
                plan["geometry_verified"] is False,

            "correct_status":
                plan["plan_status"]
                == "insufficient_evidence"
        })

    elif layout in (
        "multi_subject",
        "fit_with_blur"
    ):

        metrics = plan["group_metrics"]

        group_bbox = metrics["group_bbox"]

        checks.update({
            "valid_group_bbox": validate_bbox(
                group_bbox,
                width,
                height
            ),

            "group_contains_all_subjects": all(
                calculate_containment(
                    bbox,
                    group_bbox
                ) >= 1 - EPSILON

                for bbox in subjects.values()
            ),

            "union_area_valid": (
                0 < metrics["subject_union_area"]
                <= metrics["group_area"] + EPSILON
            ),

            "occupancy_valid": (
                0 < metrics["group_occupancy_percent"]
                <= 100 + EPSILON
            ),

            "pair_count_correct": (
                len(metrics["pairwise_metrics"])
                == len(subjects)
                * (len(subjects) - 1) // 2
            ),

            "geometry_verified":
                plan["geometry_verified"] is True
        })

        if layout == "multi_subject":

            region = plan["crop_bbox"]

            checks.update({
                "valid_crop": validate_bbox(
                    region,
                    width,
                    height
                ),

                "integer_crop": all(
                    type(value) is int
                    for value in region
                ),

                "exact_aspect_ratio": (
                    (region[2] - region[0])
                    * ratio_height

                    ==

                    (region[3] - region[1])
                    * ratio_width
                ),

                "group_preserved": (
                    calculate_containment(
                        group_bbox,
                        region
                    ) >= 1 - EPSILON
                ),

                "padding_preserved": (
                    calculate_containment(
                        plan["padded_bbox"],
                        region
                    ) >= 1 - EPSILON
                ),

                "valid_padding": (
                    0 <= plan["applied_padding"]
                    <= plan["requested_padding"]
                ),

                "no_fallback":
                    plan["fallback"] is None,

                "no_split_candidate":
                    plan["split_screen_candidate"]
                    is False,

                "correct_status":
                    plan["plan_status"] == "planned"
            })

        else:

            fallback = plan["fallback"]

            region = fallback["source_region"]

            checks.update({
                "source_region_preserved": (
                    region == [0, 0, width, height]
                ),

                "no_invalid_crop":
                    plan["crop_bbox"] is None,

                "split_candidate_recorded":
                    plan["split_screen_candidate"]
                    is True,

                "fallback_necessary": (
                    find_adaptive_crop(
                        group_bbox,
                        width,
                        height,
                        plan["aspect_ratio"],
                        0.0
                    ) is None
                ),

                "foreground_inside_output":
                    validate_bbox(
                        fallback["foreground_bbox"],
                        fallback["output_width"],
                        fallback["output_height"]
                    ),

                "rendering_pending":
                    fallback["rendering_verified"]
                    is False,

                "correct_status":
                    plan["plan_status"] == "fallback"
            })

        actual_containment = (
            calculate_group_containment(
                subjects,
                region
            )
        )

        checks.update({
            "all_subjects_preserved":
                actual_containment[
                    "all_subjects_preserved"
                ],

            "minimum_containment_valid": (
                actual_containment[
                    "minimum_containment"
                ] >= 1 - EPSILON
            ),

            "containment_record_correct": (
                actual_containment
                == plan["containment"]
            )
        })

    else:

        checks["known_layout"] = False

    return {
        "checks": checks,

        "total_checks": len(checks),

        "passed_checks": sum(checks.values()),

        "passed": all(checks.values())
    }


# ==========================================
# 7. SCENE-LEVEL PLANNER
# ==========================================

class MultiSubjectLayoutPlanner:

    def __init__(
        self,
        geometry_analyzer=None,
        requested_padding=DEFAULT_PADDING
    ):

        self.geometry_analyzer = (
            geometry_analyzer
            or SubjectGeometryAnalyzer()
        )

        self.requested_padding = requested_padding

    def plan_scene(
        self,
        scene_id,
        object_ids,
        aspect_ratio="9:16"
    ):

        start = time.perf_counter()

        if (
            len(object_ids) < 2
            or len(set(object_ids))
                != len(object_ids)
        ):

            raise ValueError(
                "At least two unique subjects required."
            )

        geometry = (
            self.geometry_analyzer.analyze_subjects(
                scene_id,
                object_ids,
                aspect_ratio
            )
        )

        if geometry["geometry_status"] != "analyzed":

            raise ValueError(
                "Scene geometry is unavailable."
            )

        frame_plans = []

        for frame in geometry["frames"]:

            subjects = {}

            visible_objects = frame[
                "visible_objects"
            ]

            for object_id in object_ids:

                subject = visible_objects.get(
                    object_id
                )

                subjects[object_id] = (

                    subject["bbox"]

                    if subject is not None

                    else None
                )

            plan = plan_group_frame(
                subjects,
                geometry["source_width"],
                geometry["source_height"],
                aspect_ratio,
                self.requested_padding
            )

            frame_plans.append({
                "frame_id": frame["frame_id"],
                **plan
            })

        layouts = Counter(
            frame["layout"]
            for frame in frame_plans
        )

        padding = Counter(
            frame["padding_status"]
            for frame in frame_plans
        )

        observed = geometry[
            "complete_visibility_frames"
        ]

        preserved = sum(

            frame["containment"] is not None

            and frame["containment"][
                "all_subjects_preserved"
            ]

            for frame in frame_plans
        )

        crop_frames = layouts["multi_subject"]

        fallback_frames = layouts["fit_with_blur"]

        valid_metrics = [

            frame["group_metrics"]

            for frame in frame_plans

            if frame["group_metrics"] is not None
        ]

        switches = sum(

            a["layout"] != b["layout"]

            for a, b in zip(
                frame_plans,
                frame_plans[1:]
            )
        )

        return {
            "scene_id": scene_id,

            "selected_objects": object_ids,

            "aspect_ratio": aspect_ratio,

            "start_frame": geometry["start_frame"],

            "end_frame": geometry["end_frame"],

            "total_scene_frames":
                geometry["total_scene_frames"],

            "joint_visibility_frames": observed,

            "theoretical_crop_frames":
                geometry["theoretically_feasible_frames"],

            "common_crop_frames": crop_frames,

            "fallback_frames": fallback_frames,

            "missing_frames": layouts["none"],

            "full_padding_frames":
                padding["full_padding"],

            "reduced_padding_frames":
                padding["reduced_padding"],

            "preserved_frames": preserved,

            "split_screen_candidate_frames": sum(
                frame["split_screen_candidate"]
                for frame in frame_plans
            ),

            "common_crop_feasibility_percent": (
                crop_frames / observed * 100
                if observed else None
            ),

            "group_preservation_percent": (
                preserved / observed * 100
                if observed else None
            ),

            "preserved_scene_coverage_percent": (
                preserved
                / geometry["total_scene_frames"]
                * 100
            ),

            "mean_group_occupancy_percent": (
                mean(
                    item["group_occupancy_percent"]
                    for item in valid_metrics
                )
                if valid_metrics else None
            ),

            "mean_maximum_subject_gap": (
                mean(
                    item["maximum_subject_gap"]
                    for item in valid_metrics
                )
                if valid_metrics else None
            ),

            "layout_switch_count": switches,

            "layout_distribution": dict(layouts),

            "new_llm_calls": 0,

            "new_vision_inference_calls": 0,

            "split_screen_verified": False,

            "execution_verified": False,

            "processing_seconds":
                time.perf_counter() - start,

            "frames": frame_plans
        }


# ==========================================
# 8. SCENE VALIDATION
# ==========================================

def validate_group_scene(result):

    frames = result["frames"]

    frame_validations = [
        validate_group_frame(frame)
        for frame in frames
    ]

    checks = {
        "frame_count_correct": (
            len(frames)
            == result["total_scene_frames"]
        ),

        "frame_sequence_correct": (
            [f["frame_id"] for f in frames]
            == list(range(
                result["start_frame"],
                result["end_frame"]
            ))
        ),

        "frame_partition_correct": (
            result["common_crop_frames"]
            + result["fallback_frames"]
            + result["missing_frames"]
            == result["total_scene_frames"]
        ),

        "joint_visibility_accounted_for": (
            result["common_crop_frames"]
            + result["fallback_frames"]
            == result["joint_visibility_frames"]
        ),

        "padding_partition_correct": (
            result["full_padding_frames"]
            + result["reduced_padding_frames"]
            == result["common_crop_frames"]
        ),

        "all_observed_groups_preserved": (
            result["preserved_frames"]
            == result["joint_visibility_frames"]
        ),

        "integer_feasibility_within_theory": (
            result["common_crop_frames"]
            <= result["theoretical_crop_frames"]
        ),

        "split_candidates_match_fallbacks": (
            result["split_screen_candidate_frames"]
            == result["fallback_frames"]
        ),

        "selected_objects_unchanged": all(
            frame["selected_objects"]
            == result["selected_objects"]
            for frame in frames
        ),

        "no_new_inference": (
            result["new_llm_calls"] == 0
            and result["new_vision_inference_calls"] == 0
        ),

        "execution_pending":
            result["execution_verified"] is False
    }

    total_checks = len(checks) + sum(
        item["total_checks"]
        for item in frame_validations
    )

    passed_checks = sum(checks.values()) + sum(
        item["passed_checks"]
        for item in frame_validations
    )

    return {
        "checks": checks,

        "frame_validations": frame_validations,

        "total_checks": total_checks,

        "passed_checks": passed_checks,

        "passed": total_checks == passed_checks
    }


# ==========================================
# 9. OFFLINE TESTS
# ==========================================

def run_offline_tests():

    records = []

    def record(name, passed):

        records.append({
            "test": name,
            "passed": bool(passed)
        })

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    record(
        "group_bbox",

        calculate_group_bbox([
            [100, 100, 300, 500],
            [400, 200, 600, 600]
        ]) == [100, 100, 600, 600]
    )

    record(
        "separated_union_area",

        calculate_union_area([
            [0, 0, 100, 100],
            [200, 0, 300, 100]
        ]) == 20000
    )

    record(
        "overlapping_union_area",

        calculate_union_area([
            [0, 0, 100, 100],
            [50, 0, 150, 100]
        ]) == 15000
    )

    record(
        "identical_union_area",

        calculate_union_area([
            [0, 0, 100, 100],
            [0, 0, 100, 100]
        ]) == 10000
    )

    record(
        "nested_union_area",

        calculate_union_area([
            [0, 0, 100, 100],
            [20, 20, 50, 50]
        ]) == 10000
    )

    record(
        "three_subject_union_area",

        calculate_union_area([
            [0, 0, 100, 100],
            [50, 0, 150, 100],
            [100, 0, 200, 100]
        ]) == 20000
    )

    record(
        "horizontal_subject_gap",

        calculate_bbox_gap(
            [0, 0, 100, 100],
            [200, 0, 300, 100]
        ) == 100
    )

    record(
        "overlapping_subject_gap",

        calculate_bbox_gap(
            [0, 0, 100, 100],
            [50, 0, 150, 100]
        ) == 0
    )

    # Verify minimum containment detects
    # a partially excluded subject.
    containment = calculate_group_containment(
        {
            "A": [0, 0, 100, 100],
            "B": [100, 0, 200, 100]
        },
        [0, 0, 150, 100]
    )

    record(
        "minimum_containment",

        containment["minimum_containment"] == 0.5
    )

    record(
        "mean_containment",

        containment["mean_containment"] == 0.75
    )

    record(
        "partial_group_rejected",

        not containment["all_subjects_preserved"]
    )

    cases = [
        (
            "nearby_subjects",
            {
                "A": [700, 200, 850, 800],
                "B": [900, 200, 1050, 800]
            },
            "9:16",
            "multi_subject"
        ),
        (
            "distant_subjects",
            {
                "A": [100, 200, 400, 800],
                "B": [1500, 200, 1800, 800]
            },
            "9:16",
            "fit_with_blur"
        ),
        (
            "distant_subjects_landscape",
            {
                "A": [100, 200, 400, 800],
                "B": [1500, 200, 1800, 800]
            },
            "16:9",
            "multi_subject"
        ),
        (
            "overlapping_subjects",
            {
                "A": [700, 200, 1000, 800],
                "B": [800, 200, 1100, 800]
            },
            "9:16",
            "multi_subject"
        ),
        (
            "three_subject_group",
            {
                "A": [700, 200, 800, 800],
                "B": [850, 200, 950, 800],
                "C": [1000, 200, 1100, 800]
            },
            "9:16",
            "multi_subject"
        ),
        (
            "reduced_group_padding",
            {
                "A": [600, 200, 850, 800],
                "B": [900, 200, 1200, 800]
            },
            "9:16",
            "multi_subject"
        ),
        (
            "missing_subject",
            {
                "A": [700, 200, 850, 800],
                "B": None
            },
            "9:16",
            "none"
        ),
        (
            "all_subjects_missing",
            {
                "A": None,
                "B": None
            },
            "9:16",
            "none"
        ),
        (
            "invalid_subject_bbox",
            {
                "A": [700, 200, 850, 800],
                "B": [-10, 200, 500, 800]
            },
            "9:16",
            "none"
        ),
        (
            "group_too_tall",
            {
                "A": [700, 0, 850, 1140],
                "B": [900, 0, 1050, 1140]
            },
            "9:16",
            "fit_with_blur"
        ),
        (
            "boundary_subjects",
            {
                "A": [0, 100, 150, 700],
                "B": [200, 100, 350, 700]
            },
            "9:16",
            "multi_subject"
        )
    ]

    for name, subjects, ratio, expected in cases:

        plan = plan_group_frame(
            subjects,
            1920,
            1140,
            ratio
        )

        validation = validate_group_frame(plan)

        passed = (
            plan["layout"] == expected
            and validation["passed"]
        )

        if name == "reduced_group_padding":

            passed = (
                passed
                and plan["padding_status"]
                    == "reduced_padding"
            )

        record(name, passed)

    invalid_cases = [
        (
            "single_subject_rejected",
            {"A": [100, 100, 200, 200]},
            "9:16",
            0.1
        ),
        (
            "empty_group_rejected",
            {},
            "9:16",
            0.1
        ),
        (
            "invalid_ratio_rejected",
            {"A": None, "B": None},
            "2:7",
            0.1
        ),
        (
            "invalid_padding_rejected",
            {"A": None, "B": None},
            "9:16",
            -0.1
        ),
        (
            "boolean_padding_rejected",
            {"A": None, "B": None},
            "9:16",
            True
        )
    ]

    for name, subjects, ratio, padding in invalid_cases:

        rejected = False

        try:

            plan_group_frame(
                subjects,
                1920,
                1140,
                ratio,
                padding
            )

        except ValueError:

            rejected = True

        record(name, rejected)

    return records


# ==========================================
# 10. REAL VIDEO BENCHMARK
# ==========================================

def run_real_benchmark(planner):

    # Previously selected temporally
    # compatible subject groups.
    groups = [
        (5, ["S5_ID1", "S5_ID5"]),
        (7, ["S7_ID2", "S7_ID3"])
    ]

    records = []

    for ratio in ASPECT_RATIOS:

        print(f"\nASPECT RATIO: {ratio}")
        print("-" * 70)

        for scene_id, object_ids in groups:

            result = planner.plan_scene(
                scene_id,
                object_ids,
                ratio
            )

            validation = validate_group_scene(
                result
            )

            records.append({
                "scene_id": scene_id,

                "aspect_ratio": ratio,

                "analysis": result,

                "validation": validation,

                "passed": validation["passed"]
            })

            print(
                f"Scene {scene_id} | "
                f"Joint: {result['joint_visibility_frames']} | "
                f"Crop: {result['common_crop_frames']} | "
                f"Fallback: {result['fallback_frames']} | "
                f"Missing: {result['missing_frames']} | "
                f"Switches: {result['layout_switch_count']} | "
                f"{'PASS' if validation['passed'] else 'FAIL'}"
            )

    return records


# ==========================================
# 11. ASPECT RATIO SUMMARY
# ==========================================

def summarize_ratios(records):

    summaries = {}

    for ratio in ASPECT_RATIOS:

        selected = [
            record["analysis"]
            for record in records
            if record["aspect_ratio"] == ratio
        ]

        observed = sum(
            item["joint_visibility_frames"]
            for item in selected
        )

        crops = sum(
            item["common_crop_frames"]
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

        total_frames = sum(
            item["total_scene_frames"]
            for item in selected
        )

        summaries[ratio] = {
            "experiments": len(selected),

            "total_frame_instances": total_frames,

            "joint_visibility_frames": observed,

            "theoretical_crop_frames": theoretical,

            "common_crop_frames": crops,

            "integer_feasibility_loss":
                theoretical - crops,

            "fallback_frames": sum(
                item["fallback_frames"]
                for item in selected
            ),

            "missing_frames": sum(
                item["missing_frames"]
                for item in selected
            ),

            "full_padding_frames": sum(
                item["full_padding_frames"]
                for item in selected
            ),

            "reduced_padding_frames": sum(
                item["reduced_padding_frames"]
                for item in selected
            ),

            "split_screen_candidate_frames": sum(
                item["split_screen_candidate_frames"]
                for item in selected
            ),

            "preserved_frames": preserved,

            "common_crop_feasibility_percent": (
                crops / observed * 100
                if observed else None
            ),

            "group_preservation_percent": (
                preserved / observed * 100
                if observed else None
            ),

            "scene_coverage_percent": (
                preserved / total_frames * 100
            ),

            "layout_switches": sum(
                item["layout_switch_count"]
                for item in selected
            )
        }

    return summaries


# ==========================================
# 12. MAIN
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 70)
    print("MULTI-SUBJECT LAYOUT FEASIBILITY")
    print("=" * 70)

    offline = run_offline_tests()

    if not all(
        item["passed"] for item in offline
    ):

        raise RuntimeError(
            "Offline group tests failed."
        )

    planner = MultiSubjectLayoutPlanner()

    real = run_real_benchmark(planner)

    ratio_summaries = summarize_ratios(real)

    total_checks = sum(
        item["validation"]["total_checks"]
        for item in real
    )

    passed_checks = sum(
        item["validation"]["passed_checks"]
        for item in real
    )

    passed = (
        all(item["passed"] for item in offline)
        and all(item["passed"] for item in real)
    )

    summary = {
        "offline_tests": len(offline),

        "passed_offline_tests": sum(
            item["passed"]
            for item in offline
        ),

        "real_group_experiments": len(real),

        "passed_real_experiments": sum(
            item["passed"]
            for item in real
        ),

        "total_validation_checks": total_checks,

        "passed_validation_checks": passed_checks,

        "unique_groups_analyzed": len({
            (
                item["scene_id"],
                tuple(
                    item["analysis"]["selected_objects"]
                )
            )
            for item in real
        }),

        "total_frame_instances": sum(
            item["analysis"]["total_scene_frames"]
            for item in real
        ),

        "joint_visibility_frame_instances": sum(
            item["analysis"]["joint_visibility_frames"]
            for item in real
        ),

        "average_scene_planning_ms": mean(
            item["analysis"]["processing_seconds"]
            * 1000
            for item in real
        ),

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "multi_subject_planning_passed": passed,

        "split_screen_verified": False,

        "execution_verified": False,

        "total_benchmark_seconds":
            time.perf_counter() - start
    }

    report = {
        "schema_version": "1.0",

        "phase": "9.7.4",

        "configuration": {
            "requested_padding": DEFAULT_PADDING,

            "minimum_subject_count": 2,

            "required_individual_containment": 1.0,

            "aspect_ratios": ASPECT_RATIOS,

            "fallback_layout": "fit_with_blur"
        },

        "summary": summary,

        "aspect_ratio_summaries": ratio_summaries,

        "offline_tests": offline,

        "real_group_results": real,

        "limitations": [
            "Predicted bounding boxes are used.",

            "Previously selected groups are reused.",

            "Missing subjects are not interpolated.",

            "Group padding uses the enclosing rectangle.",

            "Spatial occupancy uses bounding boxes, not masks.",

            "Split-screen candidates are not executable plans.",

            "User-intent enforcement is pending.",

            "Layout transitions are not stabilized.",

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

    print("\n" + "=" * 70)
    print("MULTI-SUBJECT BENCHMARK SUMMARY")
    print("=" * 70)

    print(json.dumps(summary, indent=4))

    print("\nASPECT RATIO SUMMARIES")

    print(json.dumps(ratio_summaries, indent=4))

    print(f"\nReport saved: {REPORT_PATH}")

    if not passed:
        raise SystemExit(1)

    return report


if __name__ == "__main__":

    main()