import json
import math
import time

from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean


# ==========================================
# 1. CONFIGURATION
# ==========================================

OUTPUT = Path("output")

TRAJECTORY_PATH = (
    OUTPUT / "final_camera_trajectories.json"
)

CAMERA_PATH = (
    OUTPUT / "camera_movement_evaluation.json"
)

EFFECTS_PATH = (
    OUTPUT / "context_effects_evaluation.json"
)

REPORT_PATH = (
    OUTPUT / "comprehensive_layout_evaluation.json"
)

EPSILON = 1e-8

ASPECT_RATIOS = {
    "9:16": (9, 16),
    "16:9": (16, 9),
    "1:1": (1, 1),
    "4:5": (4, 5)
}

VALID_LAYOUTS = {
    "single_subject",
    "multi_subject",
    "split_screen",
    "fit_with_blur",
    "none"
}

MOTION_FIELDS = {
    "speed": "speed",
    "acceleration": "acceleration_magnitude",
    "jerk": "jerk_magnitude"
}


# ==========================================
# 2. GENERAL UTILITIES
# ==========================================

def load_json(path):

    if not path.exists():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def ratio(numerator, denominator):

    if denominator == 0:
        return None

    return numerator / denominator


def valid_bbox(bbox, width, height):

    if not isinstance(bbox, (list, tuple)):
        return False

    if len(bbox) != 4:
        return False

    if not all(
        type(value) in (int, float)
        and math.isfinite(value)
        for value in bbox
    ):
        return False

    x1, y1, x2, y2 = bbox

    return (
        0 <= x1 < x2 <= width
        and 0 <= y1 < y2 <= height
    )


def bbox_area(bbox):

    return (
        max(0, bbox[2] - bbox[0])
        * max(0, bbox[3] - bbox[1])
    )


def intersection_area(a, b):

    intersection = [
        max(a[0], b[0]),
        max(a[1], b[1]),
        min(a[2], b[2]),
        min(a[3], b[3])
    ]

    return bbox_area(intersection)


def calculate_containment(subject, viewport):

    return ratio(
        intersection_area(subject, viewport),
        bbox_area(subject)
    )


# ==========================================
# 3. RECTANGLE UNION AREA
# ==========================================

def calculate_union_area(rectangles):

    if not rectangles:
        return 0.0

    x_coordinates = sorted({
        coordinate

        for rectangle in rectangles

        for coordinate in (
            rectangle[0],
            rectangle[2]
        )
    })

    total_area = 0.0

    for left, right in zip(
        x_coordinates,
        x_coordinates[1:]
    ):

        strip_width = right - left

        intervals = sorted([
            (rectangle[1], rectangle[3])

            for rectangle in rectangles

            if (
                rectangle[0] < right
                and rectangle[2] > left
            )
        ])

        if not intervals:
            continue

        merged_height = 0.0

        start, end = intervals[0]

        for next_start, next_end in intervals[1:]:

            if next_start <= end:

                end = max(end, next_end)

            else:

                merged_height += end - start

                start, end = next_start, next_end

        merged_height += end - start

        total_area += (
            strip_width * merged_height
        )

    return total_area


# ==========================================
# 4. STATISTICAL UTILITIES
# ==========================================

def summarize_values(values):

    values = [
        value for value in values
        if value is not None
    ]

    if not values:

        return {
            "sample_count": 0,
            "mean": None,
            "maximum": None,
            "minimum": None,
            "rms": None,
            "sum": 0.0,
            "sum_squared": 0.0
        }

    sum_squared = sum(
        value ** 2
        for value in values
    )

    return {
        "sample_count": len(values),

        "mean": mean(values),

        "maximum": max(values),

        "minimum": min(values),

        "rms": math.sqrt(
            sum_squared / len(values)
        ),

        "sum": sum(values),

        "sum_squared": sum_squared
    }


def pool_statistics(statistics):

    available = [
        item for item in statistics
        if item["sample_count"] > 0
    ]

    if not available:
        return summarize_values([])

    count = sum(
        item["sample_count"]
        for item in available
    )

    total = sum(
        item["sum"]
        for item in available
    )

    sum_squared = sum(
        item["sum_squared"]
        for item in available
    )

    return {
        "sample_count": count,

        "mean": total / count,

        "maximum": max(
            item["maximum"]
            for item in available
        ),

        "minimum": min(
            item["minimum"]
            for item in available
        ),

        "rms": math.sqrt(
            sum_squared / count
        ),

        "sum": total,

        "sum_squared": sum_squared
    }


# ==========================================
# 5. FRAME-LEVEL GEOMETRY EVALUATION
# ==========================================

def evaluate_frame(
    frame,
    width,
    height,
    aspect_ratio
):

    errors = []

    selected = frame["selected_objects"]

    layout = frame["layout"]

    viewports = frame["viewports"]

    subjects = frame["subject_bboxes"]

    result = {
        "frame_id": frame["frame_id"],

        "layout": layout,

        "geometry_available": False,

        "subject_assignments": 0,

        "preserved_assignments": 0,

        "containment_values": [],

        "source_retention": None,

        "fallback_used": False,

        "motion_values": {
            name: []
            for name in MOTION_FIELDS
        },

        "errors": errors
    }

    if layout not in VALID_LAYOUTS:

        errors.append("unknown_layout")

        return result

    if not selected or len(selected) != len(set(selected)):

        errors.append("invalid_selected_subjects")

    if layout == "none":

        if viewports:
            errors.append(
                "missing_geometry_has_viewports"
            )

        return result

    result["geometry_available"] = True

    result["fallback_used"] = (
        layout == "fit_with_blur"
    )

    if not viewports:

        errors.append("missing_viewports")

        return result

    expected_count = (
        2 if layout == "split_screen" else 1
    )

    if len(viewports) != expected_count:

        errors.append("invalid_viewport_count")

    if layout == "single_subject" and len(selected) != 1:

        errors.append("invalid_single_subject_count")

    if layout in ("multi_subject", "split_screen"):

        if len(selected) < 2:

            errors.append("invalid_multi_subject_count")

    assigned_objects = []

    valid_regions = []

    for viewport in viewports:

        crop = viewport["crop_bbox"]

        object_ids = viewport["object_ids"]

        assigned_objects.extend(object_ids)

        if not valid_bbox(crop, width, height):

            errors.append("invalid_crop_bounds")

            continue

        valid_regions.append(crop)

        crop_width = crop[2] - crop[0]
        crop_height = crop[3] - crop[1]

        # Validate aspect ratio for regular crops.
        if layout in (
            "single_subject",
            "multi_subject"
        ):

            p, q = ASPECT_RATIOS[aspect_ratio]

            if not math.isclose(
                crop_width * q,
                crop_height * p,
                abs_tol=EPSILON
            ):

                errors.append("crop_aspect_ratio_mismatch")

        # Split-screen crops must match their panels.
        if layout == "split_screen":

            panel = viewport.get("panel_bbox")

            if (
                not isinstance(panel, (list, tuple))
                or len(panel) != 4
                or bbox_area(panel) <= 0
            ):

                errors.append("invalid_panel_geometry")

            else:

                panel_width = panel[2] - panel[0]
                panel_height = panel[3] - panel[1]

                if not math.isclose(
                    crop_width * panel_height,
                    crop_height * panel_width,
                    abs_tol=EPSILON
                ):

                    errors.append(
                        "split_screen_aspect_ratio_mismatch"
                    )

        # Full-source fallback must retain all pixels.
        if layout == "fit_with_blur":

            if list(crop) != [0, 0, width, height]:

                errors.append(
                    "fallback_does_not_preserve_source"
                )

        for object_id in object_ids:

            result["subject_assignments"] += 1

            subject = subjects.get(object_id)

            if not valid_bbox(subject, width, height):

                errors.append(
                    f"invalid_subject_bbox:{object_id}"
                )

                continue

            containment = calculate_containment(
                subject,
                crop
            )

            result["containment_values"].append(
                containment
            )

            if containment >= 1 - EPSILON:

                result["preserved_assignments"] += 1

            else:

                errors.append(
                    f"subject_clipped:{object_id}"
                )

        # Reuse stored motion samples.
        # Static fallback is excluded from tracking metrics.
        if layout != "fit_with_blur":

            for name, field in MOTION_FIELDS.items():

                value = viewport.get(field)

                if value is None:
                    continue

                if (
                    type(value) not in (int, float)
                    or not math.isfinite(value)
                    or value < 0
                ):

                    errors.append(
                        f"invalid_motion_sample:{name}"
                    )

                    continue

                result["motion_values"][name].append(
                    value
                )

    if Counter(assigned_objects) != Counter(selected):

        errors.append(
            "subject_assignment_mismatch"
        )

    result["source_retention"] = ratio(
        calculate_union_area(valid_regions),
        width * height
    )

    if not (
        0 <= result["source_retention"]
        <= 1 + EPSILON
    ):

        errors.append("invalid_source_retention")

    return result


# ==========================================
# 6. TRAJECTORY-LEVEL EVALUATION
# ==========================================

def evaluate_trajectory(trajectory):

    start = time.perf_counter()

    width = trajectory["source_width"]
    height = trajectory["source_height"]

    aspect_ratio = trajectory["aspect_ratio"]

    frames = trajectory["frames"]

    errors = []

    if width <= 0 or height <= 0:
        raise ValueError("Invalid source dimensions")

    if aspect_ratio not in ASPECT_RATIOS:
        raise ValueError("Unsupported aspect ratio")

    if not frames:
        errors.append("empty_trajectory")

    if len(frames) != trajectory["total_scene_frames"]:

        errors.append("frame_count_mismatch")

    frame_results = []

    visible_transitions = 0
    visible_switches = 0

    previous = None

    for frame in frames:

        if (
            frame["selected_objects"]
            != trajectory["selected_objects"]
        ):

            errors.append(
                f"subject_identity_mismatch:"
                f"{frame['frame_id']}"
            )

        evaluated = evaluate_frame(
            frame,
            width,
            height,
            aspect_ratio
        )

        frame_results.append(evaluated)

        for error in evaluated["errors"]:

            errors.append(
                f"frame_{frame['frame_id']}:{error}"
            )

        if previous is not None:

            consecutive = (
                frame["frame_id"]
                == previous["frame_id"] + 1
            )

            if not consecutive:

                errors.append(
                    "nonconsecutive_frame_sequence"
                )

            if (
                consecutive
                and previous["layout"] != "none"
                and frame["layout"] != "none"
            ):

                visible_transitions += 1

                old_signature = (
                    previous["layout"],
                    previous.get("arrangement")
                )

                new_signature = (
                    frame["layout"],
                    frame.get("arrangement")
                )

                if old_signature != new_signature:

                    visible_switches += 1

        previous = frame

    valid_frames = sum(
        frame["geometry_available"]
        for frame in frame_results
    )

    fallback_frames = sum(
        frame["fallback_used"]
        for frame in frame_results
    )

    assignments = sum(
        frame["subject_assignments"]
        for frame in frame_results
    )

    preserved = sum(
        frame["preserved_assignments"]
        for frame in frame_results
    )

    retention_values = [
        frame["source_retention"]

        for frame in frame_results

        if frame["source_retention"] is not None
    ]

    containment_values = [
        value

        for frame in frame_results

        for value in frame["containment_values"]
    ]

    motion = {}

    for name in MOTION_FIELDS:

        samples = [
            value

            for frame in frame_results

            for value in frame["motion_values"][name]
        ]

        motion[name] = summarize_values(samples)

    return {
        "scene_id": trajectory["scene_id"],

        "aspect_ratio": aspect_ratio,

        "planning_mode": trajectory["planning_mode"],

        "selected_objects": trajectory["selected_objects"],

        "total_frames": len(frames),

        "valid_geometry_frames": valid_frames,

        "missing_geometry_frames": (
            len(frames) - valid_frames
        ),

        "geometry_coverage": ratio(
            valid_frames,
            len(frames)
        ),

        "fallback_frames": fallback_frames,

        "fallback_rate": ratio(
            fallback_frames,
            valid_frames
        ),

        "subject_assignments": assignments,

        "preserved_assignments": preserved,

        "subject_preservation_rate": ratio(
            preserved,
            assignments
        ),

        "containment_statistics":
            summarize_values(containment_values),

        "source_retention_statistics":
            summarize_values(retention_values),

        "visible_transitions": visible_transitions,

        "visible_layout_switches": visible_switches,

        "layout_switch_rate": ratio(
            visible_switches,
            visible_transitions
        ),

        "tracking_motion": motion,

        "layout_distribution": dict(
            Counter(
                frame["layout"]
                for frame in frames
            )
        ),

        "error_count": len(errors),

        "errors": errors,

        "passed": not errors,

        "rendering_verified": False,

        "processing_seconds": (
            time.perf_counter() - start
        )
    }


# ==========================================
# 7. AGGREGATE BENCHMARK METRICS
# ==========================================

def aggregate_results(results):

    total_frames = sum(
        r["total_frames"] for r in results
    )

    valid_frames = sum(
        r["valid_geometry_frames"]
        for r in results
    )

    fallback_frames = sum(
        r["fallback_frames"]
        for r in results
    )

    assignments = sum(
        r["subject_assignments"]
        for r in results
    )

    preserved = sum(
        r["preserved_assignments"]
        for r in results
    )

    switches = sum(
        r["visible_layout_switches"]
        for r in results
    )

    transitions = sum(
        r["visible_transitions"]
        for r in results
    )

    distribution = Counter()

    for result in results:

        distribution.update(
            result["layout_distribution"]
        )

    return {
        "experiments": len(results),

        "passed_experiments": sum(
            r["passed"] for r in results
        ),

        "total_frame_instances": total_frames,

        "valid_geometry_frames": valid_frames,

        "missing_geometry_frames": (
            total_frames - valid_frames
        ),

        "geometry_coverage": ratio(
            valid_frames,
            total_frames
        ),

        "fallback_frames": fallback_frames,

        "fallback_rate": ratio(
            fallback_frames,
            valid_frames
        ),

        "subject_assignments": assignments,

        "preserved_assignments": preserved,

        "subject_preservation_rate": ratio(
            preserved,
            assignments
        ),

        "source_retention_statistics":
            pool_statistics([
                r["source_retention_statistics"]
                for r in results
            ]),

        "containment_statistics":
            pool_statistics([
                r["containment_statistics"]
                for r in results
            ]),

        "visible_layout_switches": switches,

        "visible_transitions": transitions,

        "layout_switch_rate": ratio(
            switches,
            transitions
        ),

        "tracking_motion": {
            name: pool_statistics([
                r["tracking_motion"][name]
                for r in results
            ])

            for name in MOTION_FIELDS
        },

        "layout_distribution": dict(distribution),

        "geometry_errors": sum(
            r["error_count"] for r in results
        )
    }


# ==========================================
# 8. PARETO DOMINANCE
# ==========================================

def objective_vector(result):

    values = [
        result["geometry_coverage"],

        result["subject_preservation_rate"],

        result["source_retention_statistics"]["mean"],

        result["fallback_rate"],

        result["layout_switch_rate"]
    ]

    if any(value is None for value in values):

        return None

    # Convert minimization objectives into
    # maximization objectives.

    return (
        values[0],
        values[1],
        values[2],
        1 - values[3],
        1 - values[4]
    )


def dominates(a, b):

    if a is None or b is None:
        return False

    no_worse = all(
        x >= y - EPSILON
        for x, y in zip(a, b)
    )

    strictly_better = any(
        x > y + EPSILON
        for x, y in zip(a, b)
    )

    return no_worse and strictly_better


def calculate_pareto_front(results):

    candidates = [
        result

        for result in results

        if (
            result["passed"]
            and objective_vector(result) is not None
        )
    ]

    front = []

    for candidate in candidates:

        candidate_vector = objective_vector(
            candidate
        )

        is_dominated = any(
            other is not candidate

            and dominates(
                objective_vector(other),
                candidate_vector
            )

            for other in candidates
        )

        if not is_dominated:

            front.append({
                "planning_mode":
                    candidate["planning_mode"],

                "aspect_ratio":
                    candidate["aspect_ratio"],

                "objectives":
                    list(candidate_vector)
            })

    return {
        "comparable_candidates": len(candidates),

        "pareto_optimal_candidates": len(front),

        "pareto_front": front
    }


# ==========================================
# 9. COMPARABLE EXPERIMENT GROUPS
# ==========================================

def build_comparison_groups(results):

    groups = defaultdict(list)

    for result in results:

        key = (
            result["scene_id"],
            result["aspect_ratio"],
            tuple(result["selected_objects"])
        )

        groups[key].append(result)

    comparisons = []

    for key, candidates in groups.items():

        # Do not compare strategies evaluated
        # on different frame counts.

        comparable = (
            len({
                (
                    c["total_frames"],
                    c["valid_geometry_frames"]
                )

                for c in candidates
            }) == 1
        )

        if comparable and len(candidates) > 1:

            pareto = calculate_pareto_front(
                candidates
            )

        else:

            pareto = None

        comparisons.append({
            "scene_id": key[0],

            "aspect_ratio": key[1],

            "selected_objects": list(key[2]),

            "candidate_count": len(candidates),

            "comparable_frame_counts": comparable,

            "pareto_analysis": pareto
        })

    return comparisons


# ==========================================
# 10. OFFLINE TESTS
# ==========================================

def run_offline_tests():

    tests = {
        "rectangle_area":
            bbox_area([0, 0, 10, 10]) == 100,

        "intersection_area":
            intersection_area(
                [0, 0, 10, 10],
                [5, 5, 15, 15]
            ) == 25,

        "full_containment":
            calculate_containment(
                [2, 2, 5, 5],
                [0, 0, 10, 10]
            ) == 1.0,

        "partial_containment":
            calculate_containment(
                [0, 0, 10, 10],
                [0, 0, 5, 10]
            ) == 0.5,

        "zero_containment":
            calculate_containment(
                [0, 0, 10, 10],
                [20, 20, 30, 30]
            ) == 0,

        "single_rectangle_union":
            calculate_union_area([
                [0, 0, 10, 10]
            ]) == 100,

        "overlapping_rectangle_union":
            calculate_union_area([
                [0, 0, 10, 10],
                [5, 0, 15, 10]
            ]) == 150,

        "identical_rectangle_union":
            calculate_union_area([
                [0, 0, 10, 10],
                [0, 0, 10, 10]
            ]) == 100,

        "disjoint_rectangle_union":
            calculate_union_area([
                [0, 0, 10, 10],
                [20, 0, 30, 10]
            ]) == 200,

        "nested_rectangle_union":
            calculate_union_area([
                [0, 0, 10, 10],
                [2, 2, 5, 5]
            ]) == 100,

        "empty_union":
            calculate_union_area([]) == 0,

        "undefined_ratio":
            ratio(0, 0) is None,

        "valid_bbox":
            valid_bbox([0, 0, 10, 10], 10, 10),

        "out_of_bounds_bbox":
            not valid_bbox(
                [-1, 0, 10, 10], 10, 10
            ),

        "zero_area_bbox":
            not valid_bbox(
                [0, 0, 0, 10], 10, 10
            ),

        "pareto_dominance":
            dominates(
                (1.0, 0.8),
                (1.0, 0.5)
            ),

        "pareto_tradeoff":
            not dominates(
                (1.0, 0.5),
                (0.8, 0.9)
            ),

        "pareto_equal_not_dominant":
            not dominates(
                (1.0, 1.0),
                (1.0, 1.0)
            )
    }

    pooled = pool_statistics([
        summarize_values([3]),
        summarize_values([4, 5])
    ])

    tests["pooled_mean"] = math.isclose(
        pooled["mean"],
        4.0
    )

    tests["pooled_rms"] = math.isclose(
        pooled["rms"],
        math.sqrt(50 / 3)
    )

    tests["empty_statistics"] = (
        summarize_values([])["rms"] is None
    )

    frame = {
        "frame_id": 0,

        "layout": "single_subject",

        "selected_objects": ["A"],

        "subject_bboxes": {
            "A": [20, 20, 40, 40]
        },

        "viewports": [
            {
                "object_ids": ["A"],
                "crop_bbox": [0, 0, 50, 50]
            }
        ]
    }

    evaluated = evaluate_frame(
        frame, 100, 100, "1:1"
    )

    tests["valid_frame_geometry"] = (
        not evaluated["errors"]
    )

    tests["frame_source_retention"] = (
        evaluated["source_retention"] == 0.25
    )

    tests["frame_subject_preservation"] = (
        evaluated["preserved_assignments"] == 1
    )

    invalid_frame = {
        **frame,

        "viewports": [
            {
                "object_ids": ["A"],
                "crop_bbox": [0, 0, 30, 30]
            }
        ]
    }

    evaluated = evaluate_frame(
        invalid_frame, 100, 100, "1:1"
    )

    tests["clipped_subject_detected"] = (
        bool(evaluated["errors"])
    )

    for name, passed in tests.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    return tests


# ==========================================
# 11. MAIN BENCHMARK
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 65)
    print("COMPREHENSIVE LAYOUT EVALUATION")
    print("=" * 65)

    tests = run_offline_tests()

    if not all(tests.values()):

        raise RuntimeError(
            "Offline tests failed."
        )

    source = load_json(TRAJECTORY_PATH)

    camera = load_json(CAMERA_PATH)

    effects = load_json(EFFECTS_PATH)

    if source["phase"] != "9.7.6.4":

        raise ValueError(
            "Unexpected trajectory phase."
        )

    if camera["phase"] != "9.7.6.4":

        raise ValueError(
            "Unexpected camera evaluation phase."
        )

    if effects["phase"] != "9.7.7.5":

        raise ValueError(
            "Unexpected effects evaluation phase."
        )

    if not camera["summary"][
        "camera_movement_evaluation_passed"
    ]:

        raise ValueError(
            "Camera evaluation failed."
        )

    if not effects["summary"][
        "context_effects_evaluation_passed"
    ]:

        raise ValueError(
            "Context effects evaluation failed."
        )

    trajectories = source["trajectories"]

    if not trajectories:

        raise ValueError(
            "Empty trajectory bank."
        )

    seen = set()

    results = []

    for trajectory in trajectories:

        key = (
            trajectory["scene_id"],
            trajectory["aspect_ratio"],
            trajectory["planning_mode"],
            tuple(trajectory["selected_objects"])
        )

        if key in seen:

            raise ValueError(
                f"Duplicate trajectory: {key}"
            )

        seen.add(key)

        if not trajectory["passed"]:

            raise ValueError(
                f"Failed upstream trajectory: {key}"
            )

        result = evaluate_trajectory(
            trajectory
        )

        results.append(result)

        print(
            f"Scene {result['scene_id']} | "
            f"{result['aspect_ratio']} | "
            f"{result['planning_mode']} | "
            f"{'PASS' if result['passed'] else 'FAIL'}"
        )

    # --------------------------------------
    # Aspect ratio comparison
    # --------------------------------------

    aspect_ratio_summaries = {}

    for aspect_ratio in ASPECT_RATIOS:

        subset = [
            result

            for result in results

            if result["aspect_ratio"] == aspect_ratio
        ]

        if subset:

            aspect_ratio_summaries[aspect_ratio] = (
                aggregate_results(subset)
            )

    # --------------------------------------
    # Planning mode comparison
    # --------------------------------------

    planning_mode_summaries = {}

    for mode in sorted({
        result["planning_mode"]
        for result in results
    }):

        subset = [
            result

            for result in results

            if result["planning_mode"] == mode
        ]

        planning_mode_summaries[mode] = (
            aggregate_results(subset)
        )

    comparisons = build_comparison_groups(
        results
    )

    overall = aggregate_results(results)

    # --------------------------------------
    # Cross-stage consistency checks
    # --------------------------------------

    camera_summary = camera["summary"]

    effects_summary = effects["summary"]

    checks = {
        "all_trajectories_passed":
            all(r["passed"] for r in results),

        "trajectory_count_consistency":
            len(results)
            == camera_summary[
                "final_trajectory_experiments"
            ],

        "camera_frame_count_consistency":
            overall["total_frame_instances"]
            == camera_summary[
                "total_frame_instances"
            ],

        "effects_frame_count_consistency":
            overall["total_frame_instances"]
            == effects_summary[
                "source_frame_instances"
            ],

        "geometry_coverage_consistency":
            overall["valid_geometry_frames"]
            == camera_summary[
                "active_frame_instances"
            ],

        "complete_subject_preservation":
            overall["subject_preservation_rate"]
            == 1.0,

        "frame_partition_consistency":
            overall["total_frame_instances"]
            == (
                overall["valid_geometry_frames"]
                + overall["missing_geometry_frames"]
            ),

        "layout_distribution_consistency":
            sum(
                overall["layout_distribution"].values()
            ) == overall["total_frame_instances"],

        "aspect_ratio_partition_consistency":
            sum(
                item["experiments"]

                for item in
                aspect_ratio_summaries.values()
            ) == len(results),

        "planning_mode_partition_consistency":
            sum(
                item["experiments"]

                for item in
                planning_mode_summaries.values()
            ) == len(results)
    }

    passed = all(checks.values())

    summary = {
        "offline_tests": len(tests),

        "passed_offline_tests":
            sum(tests.values()),

        **overall,

        "comparison_groups": len(comparisons),

        "multi_candidate_pareto_groups": sum(
            item["pareto_analysis"] is not None

            for item in comparisons
        ),

        "cross_stage_checks": len(checks),

        "passed_cross_stage_checks":
            sum(checks.values()),

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "rendering_verified": False,

        "comprehensive_layout_evaluation_passed":
            passed,

        "ready_for_weight_sensitivity":
            passed,

        "processing_seconds": (
            time.perf_counter() - start
        )
    }

    report = {
        "schema_version": "1.0",

        "phase": "9.7.8.1",

        "summary": summary,

        "offline_tests": tests,

        "cross_stage_checks": checks,

        "aspect_ratio_summaries":
            aspect_ratio_summaries,

        "planning_mode_summaries":
            planning_mode_summaries,

        "comparison_groups":
            comparisons,

        "trajectory_evaluations":
            results,

        "limitations": [
            "Evaluation uses existing trajectory experiments.",

            "Frame instances repeat across configurations.",

            "Source retention uses union area of viewports.",

            "Source retention is not semantic context retention.",

            "Subject preservation uses bounding boxes.",

            "Motion statistics reuse stored derivative samples.",

            "Static fallback is excluded from tracking motion.",

            "Pareto analysis excludes unavailable objectives.",

            "Pareto comparison checks matching frame counts, "
            "not independent frame-level evidence equivalence.",

            "Pareto objectives do not include perceptual quality.",

            "Split-screen panel tiling is not independently "
            "revalidated by this evaluator.",

            "No actual rendering is performed."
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

    print("\n" + "=" * 65)
    print("COMPREHENSIVE BENCHMARK SUMMARY")
    print("=" * 65)

    print(json.dumps(summary, indent=4))

    print("\nASPECT RATIO COMPARISON")

    for aspect_ratio, metrics in (
        aspect_ratio_summaries.items()
    ):

        print(
            f"\n{aspect_ratio}:"
        )

        print(json.dumps(metrics, indent=4))

    print("\nCROSS-STAGE VALIDATION")

    for name, success in checks.items():

        print(
            f"{name}: "
            f"{'PASS' if success else 'FAIL'}"
        )

    print(f"\nReport saved: {REPORT_PATH}")

    if not passed:

        raise SystemExit(1)

    return report


if __name__ == "__main__":

    main()