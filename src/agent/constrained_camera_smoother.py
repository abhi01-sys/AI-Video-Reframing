import json
import math
import time

from copy import deepcopy
from pathlib import Path
from collections import defaultdict
from statistics import mean

from src.agent.camera_trajectory_generator import (
    calculate_center,
    calculate_origin_bounds,
    contains_bbox,
    origin_is_valid,
    attach_camera_motion,
    validate_trajectory,
    summarize_motion,
    summarize_values
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

INPUT_PATH = Path(
    "output/camera_trajectory_test.json"
)

OUTPUT_PATH = Path(
    "output/constrained_camera_smoothing_test.json"
)

FIXED_ALPHA = 0.15

MIN_ALPHA = 0.10
MAX_ALPHA = 0.65

DISPLACEMENT_THRESHOLD = 80.0

STRATEGIES = (
    "fixed_ema",
    "adaptive_ema"
)

EPSILON = 1e-8

# ==========================================
# 2. BASIC MATHEMATICAL FUNCTIONS
# ==========================================

def clamp(value, lower, upper):

    if lower > upper:
        raise ValueError("Invalid bounds.")

    return max(lower, min(value, upper))

def calculate_distance(point_a, point_b):

    return math.hypot(
        point_a[0] - point_b[0],
        point_a[1] - point_b[1]
    )

def calculate_adaptive_alpha(
    displacement,
    min_alpha=MIN_ALPHA,
    max_alpha=MAX_ALPHA,
    threshold=DISPLACEMENT_THRESHOLD
):

    if not (
        0 < min_alpha <= max_alpha <= 1
    ):
        raise ValueError("Invalid alpha range.")

    if (
        not math.isfinite(threshold)
        or threshold <= 0
    ):
        raise ValueError("Invalid threshold.")

    if (
        not math.isfinite(displacement)
        or displacement < 0
    ):
        raise ValueError("Invalid displacement.")

    normalized = min(
        1.0,
        displacement / threshold
    )

    return (
        min_alpha
        + (max_alpha - min_alpha) * normalized
    )

def calculate_ema(raw, previous, alpha):

    if not 0 < alpha <= 1:
        raise ValueError("Invalid alpha.")

    return [
        alpha * raw[0]
        + (1 - alpha) * previous[0],

        alpha * raw[1]
        + (1 - alpha) * previous[1]
    ]

# ==========================================
# 3. GEOMETRIC PROJECTION
# ==========================================

def project_origin(origin, bounds):

    if not all(
        math.isfinite(value)
        for value in origin
    ):
        raise ValueError("Invalid camera origin.")

    x = clamp(
        origin[0],
        bounds["min_x"],
        bounds["max_x"]
    )

    y = clamp(
        origin[1],
        bounds["min_y"],
        bounds["max_y"]
    )

    # Integer crop coordinates.
    x = int(round(x))
    y = int(round(y))

    return [x, y]

def projection_required(origin, bounds):

    return not origin_is_valid(
        origin,
        bounds
    )

# ==========================================
# 4. UPDATE CAMERA VIEWPORT
# ==========================================

def update_viewport_origin(viewport, origin):

    x, y = origin

    width = viewport["crop_width"]
    height = viewport["crop_height"]

    viewport["camera_origin"] = [
        x, y
    ]

    viewport["crop_bbox"] = [
        x,
        y,
        x + width,
        y + height
    ]

    viewport["camera_center"] = (
        calculate_center(
            viewport["crop_bbox"]
        )
    )

    return viewport

# ==========================================
# 5. SMOOTH A SINGLE VIEWPORT
# ==========================================

def smooth_viewport(
    viewport,
    previous_origin,
    strategy,
    static_fallback=False
):

    if strategy not in STRATEGIES:
        raise ValueError(
            "Unsupported smoothing strategy."
        )

    raw_origin = list(
        viewport["camera_origin"]
    )

    bounds = viewport["origin_bounds"]

    alpha = None

    projected = False

    displacement = 0.0

    # Preserve full-source fallback.
    if static_fallback:

        proposed_origin = list(raw_origin)

        status = "static_fallback"

    # First observation of a new segment.
    elif previous_origin is None:

        proposed_origin = list(raw_origin)

        status = "segment_initialization"

    else:

        displacement = calculate_distance(
            raw_origin,
            previous_origin
        )

        if strategy == "fixed_ema":

            alpha = FIXED_ALPHA

        else:

            alpha = calculate_adaptive_alpha(
                displacement
            )

        proposed_origin = calculate_ema(
            raw_origin,
            previous_origin,
            alpha
        )

        projected = projection_required(
            proposed_origin,
            bounds
        )

        status = "smoothed"

    final_origin = project_origin(
        proposed_origin,
        bounds
    )

    update_viewport_origin(
        viewport,
        final_origin
    )

    viewport["smoothing"] = {
        "strategy": strategy,

        "status": status,

        "raw_origin": raw_origin,

        "proposed_origin": proposed_origin,

        "final_origin": final_origin,

        "alpha": alpha,

        "target_displacement": displacement,

        "projection_required": projected,

        "projection_distance": (
            calculate_distance(
                proposed_origin,
                final_origin
            )
        ),

        "raw_to_smoothed_distance": (
            calculate_distance(
                raw_origin,
                final_origin
            )
        ),

        "position_changed": (
            raw_origin != final_origin
        )
    }

    return viewport

# ==========================================
# 6. COMPARE MOTION METRICS
# ==========================================

def calculate_reduction(raw_value, smooth_value):

    if (
        raw_value is None
        or smooth_value is None
        or abs(raw_value) <= EPSILON
    ):
        return None

    return (
        (raw_value - smooth_value)
        / raw_value
    ) * 100

def compare_motion(raw_frames, smooth_frames, fps):

    raw_metrics = summarize_motion(
        raw_frames,
        fps
    )

    smooth_metrics = summarize_motion(
        smooth_frames,
        fps
    )

    metric_names = (
        "speed_pixels_per_second",

        "acceleration_pixels_per_second_squared",

        "jerk_pixels_per_second_cubed"
    )

    comparison = {}

    for name in metric_names:

        raw = raw_metrics[name]

        smooth = smooth_metrics[name]

        if (
            raw["sample_count"]
            != smooth["sample_count"]
        ):
            raise ValueError(
                "Motion sample counts differ."
            )

        comparison[name] = {
            "sample_count": raw["sample_count"],

            "raw_mean": raw["mean"],

            "smoothed_mean": smooth["mean"],

            "raw_maximum": raw["maximum"],

            "smoothed_maximum": smooth["maximum"],

            "raw_rms": raw["rms"],

            "smoothed_rms": smooth["rms"],

            "rms_reduction_percent":
                calculate_reduction(
                    raw["rms"],
                    smooth["rms"]
                )
        }

    comparison["camera_travel"] = {
        "raw_pixels": raw_metrics[
            "total_camera_travel_pixels"
        ],

        "smoothed_pixels": smooth_metrics[
            "total_camera_travel_pixels"
        ],

        "reduction_percent":
            calculate_reduction(
                raw_metrics[
                    "total_camera_travel_pixels"
                ],

                smooth_metrics[
                    "total_camera_travel_pixels"
                ]
            )
    }

    return comparison

# ==========================================
# 7. EXCLUDE STATIC FALLBACK VIEWPORTS
# ==========================================

def get_tracking_frames(frames):

    filtered = []

    for frame in frames:

        if frame["layout"] != "fit_with_blur":

            filtered.append(frame)

    return filtered

# ==========================================
# 8. SMOOTHING VALIDATION
# ==========================================

def validate_smoothed_trajectory(
    raw_result,
    smooth_frames
):

    raw_frames = raw_result["frames"]

    width = raw_result["source_width"]
    height = raw_result["source_height"]

    fps = raw_result["fps"]

    errors = []

    total_checks = 0
    passed_checks = 0

    def check(condition, name, frame_id):

        nonlocal total_checks
        nonlocal passed_checks

        total_checks += 1

        if condition:

            passed_checks += 1

        else:

            errors.append({
                "frame_id": frame_id,
                "check": name
            })

    check(
        len(raw_frames) == len(smooth_frames),
        "frame_count_preserved",
        None
    )

    for raw_frame, smooth_frame in zip(
        raw_frames,
        smooth_frames
    ):

        frame_id = raw_frame["frame_id"]

        check(
            frame_id == smooth_frame["frame_id"],
            "frame_id_preserved",
            frame_id
        )

        check(
            raw_frame["layout"]
            == smooth_frame["layout"],
            "layout_preserved",
            frame_id
        )

        check(
            raw_frame["arrangement"]
            == smooth_frame["arrangement"],
            "arrangement_preserved",
            frame_id
        )

        check(
            raw_frame["selected_objects"]
            == smooth_frame["selected_objects"],
            "selected_objects_preserved",
            frame_id
        )

        check(
            raw_frame["subject_bboxes"]
            == smooth_frame["subject_bboxes"],
            "subject_geometry_preserved",
            frame_id
        )

        raw_viewports = raw_frame["viewports"]

        smooth_viewports = (
            smooth_frame["viewports"]
        )

        check(
            len(raw_viewports)
            == len(smooth_viewports),
            "viewport_count_preserved",
            frame_id
        )

        for raw, smooth in zip(
            raw_viewports,
            smooth_viewports
        ):

            crop = smooth["crop_bbox"]

            origin = smooth["camera_origin"]

            check(
                raw["viewport_id"]
                == smooth["viewport_id"],
                "viewport_identity_preserved",
                frame_id
            )

            check(
                raw["object_ids"]
                == smooth["object_ids"],
                "subject_assignment_preserved",
                frame_id
            )

            check(
                raw["segment_id"]
                == smooth["segment_id"],
                "segment_preserved",
                frame_id
            )

            check(
                raw.get("panel_bbox")
                == smooth.get("panel_bbox"),
                "panel_geometry_preserved",
                frame_id
            )

            check(
                raw["crop_width"]
                == smooth["crop_width"]

                and

                raw["crop_height"]
                == smooth["crop_height"],

                "crop_dimensions_preserved",
                frame_id
            )

            check(
                raw["required_bbox"]
                == smooth["required_bbox"],
                "required_bbox_preserved",
                frame_id
            )

            # Independently recalculate bounds.
            expected_bounds = (
                calculate_origin_bounds(
                    raw["required_bbox"],
                    raw["crop_width"],
                    raw["crop_height"],
                    width,
                    height
                )
            )

            check(
                expected_bounds is not None
                and smooth["origin_bounds"]
                == expected_bounds,
                "origin_bounds_correct",
                frame_id
            )

            check(
                all(
                    type(value) is int
                    for value in crop
                ),
                "integer_crop_coordinates",
                frame_id
            )

            check(
                origin == crop[:2],
                "origin_matches_crop",
                frame_id
            )

            check(
                0 <= crop[0] < crop[2] <= width

                and

                0 <= crop[1] < crop[3] <= height,

                "source_boundaries_preserved",
                frame_id
            )

            check(
                origin_is_valid(
                    origin,
                    smooth["origin_bounds"]
                ),
                "feasible_camera_origin",
                frame_id
            )

            check(
                contains_bbox(
                    crop,
                    raw["required_bbox"]
                ),
                "required_region_contained",
                frame_id
            )

            check(
                crop[2] - crop[0]
                == raw["crop_width"]

                and

                crop[3] - crop[1]
                == raw["crop_height"],

                "actual_crop_size_preserved",
                frame_id
            )

            for object_id in raw["object_ids"]:

                bbox = raw_frame[
                    "subject_bboxes"
                ][object_id]

                check(
                    contains_bbox(crop, bbox),
                    "individual_subject_contained",
                    frame_id
                )

            if raw_frame["layout"] == "fit_with_blur":

                check(
                    raw["crop_bbox"]
                    == smooth["crop_bbox"],
                    "static_fallback_unchanged",
                    frame_id
                )

            if raw["velocity"] is None:

                check(
                    raw["camera_origin"]
                    == smooth["camera_origin"],
                    "segment_initial_position_preserved",
                    frame_id
                )

    # Reuse previous trajectory validator.
    motion_validation = validate_trajectory(
        smooth_frames,
        width,
        height,
        fps
    )

    total_checks += (
        motion_validation["total_checks"]
    )

    passed_checks += (
        motion_validation["passed_checks"]
    )

    errors.extend(
        motion_validation["errors"]
    )

    return {
        "total_checks": total_checks,

        "passed_checks": passed_checks,

        "errors": errors,

        "passed": total_checks == passed_checks
    }

# ==========================================
# 9. SUMMARIZE SMOOTHING ACTIVITY
# ==========================================

def summarize_smoothing(frames):

    viewports = [
        viewport

        for frame in frames

        for viewport in frame["viewports"]
    ]

    tracking = [
        v["smoothing"]

        for v in viewports

        if v["smoothing"]["status"]
        != "static_fallback"
    ]

    ema_updates = [
        item

        for item in tracking

        if item["status"] == "smoothed"
    ]

    projection_count = sum(
        item["projection_required"]
        for item in ema_updates
    )

    changed_positions = sum(
        item["position_changed"]
        for item in tracking
    )

    return {
        "total_viewport_instances":
            len(viewports),

        "tracking_viewport_instances":
            len(tracking),

        "static_fallback_instances":
            len(viewports) - len(tracking),

        "ema_updates": len(ema_updates),

        "projection_count": projection_count,

        "projection_rate_percent": (
            100 * projection_count
            / len(ema_updates)
        ) if ema_updates else None,

        "changed_positions": changed_positions,

        "alpha_statistics":
            summarize_values([
                item["alpha"]
                for item in ema_updates
            ]),

        "raw_to_smoothed_distance":
            summarize_values([
                item["raw_to_smoothed_distance"]
                for item in tracking
            ]),

        "projection_distance":
            summarize_values([
                item["projection_distance"]
                for item in ema_updates
            ])
    }

# ==========================================
# 10. CONSTRAINED CAMERA SMOOTHER
# ==========================================

class ConstrainedCameraSmoother:

    def smooth(
        self,
        trajectory_result,
        strategy="adaptive_ema"
    ):

        start = time.perf_counter()

        if strategy not in STRATEGIES:

            raise ValueError(
                "Unsupported smoothing strategy."
            )

        if not trajectory_result["passed"]:

            raise ValueError(
                "Upstream trajectory is invalid."
            )

        raw_frames = trajectory_result["frames"]

        frames = deepcopy(raw_frames)

        previous_states = {}

        fps = trajectory_result["fps"]

        for frame in frames:

            current_states = {}

            frame_id = frame["frame_id"]

            for viewport in frame["viewports"]:

                segment_id = viewport["segment_id"]

                previous = previous_states.get(
                    segment_id
                )

                previous_origin = None

                # Never smooth across missing
                # observations or segment boundaries.
                if (
                    previous is not None

                    and

                    previous["frame_id"]
                    == frame_id - 1
                ):

                    previous_origin = (
                        previous["origin"]
                    )

                smooth_viewport(
                    viewport,

                    previous_origin,

                    strategy,

                    static_fallback=(
                        frame["layout"]
                        == "fit_with_blur"
                    )
                )

                current_states[segment_id] = {
                    "frame_id": frame_id,

                    "origin": list(
                        viewport["camera_origin"]
                    )
                }

            previous_states = current_states

        # Recalculate derivatives from
        # the new camera positions.
        segment_count = attach_camera_motion(
            frames,
            fps
        )

        validation = (
            validate_smoothed_trajectory(
                trajectory_result,
                frames
            )
        )

        all_comparison = compare_motion(
            raw_frames,
            frames,
            fps
        )

        tracking_comparison = compare_motion(
            get_tracking_frames(raw_frames),

            get_tracking_frames(frames),

            fps
        )

        return {
            "scene_id":
                trajectory_result["scene_id"],

            "selected_objects":
                trajectory_result["selected_objects"],

            "aspect_ratio":
                trajectory_result["aspect_ratio"],

            "planning_mode":
                trajectory_result["planning_mode"],

            "strategy": strategy,

            "fps": fps,

            "source_width":
                trajectory_result["source_width"],

            "source_height":
                trajectory_result["source_height"],

            "total_scene_frames": len(frames),

            "continuous_segments": segment_count,

            "layout_switches":
                trajectory_result["layout_switches"],

            "all_viewport_comparison":
                all_comparison,

            "tracking_viewport_comparison":
                tracking_comparison,

            "smoothing_statistics":
                summarize_smoothing(frames),

            "validation": validation,

            "passed": validation["passed"],

            "smoothing_applied": True,

            "layout_hysteresis_applied": False,

            "execution_verified": False,

            "processing_seconds":
                time.perf_counter() - start,

            "frames": frames
        }

# ==========================================
# 11. OFFLINE UNIT TESTS
# ==========================================

def run_offline_tests():

    tests = []

    def record(name, passed):

        tests.append({
            "test": name,
            "passed": bool(passed)
        })

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    record(
        "clamp_inside",
        clamp(50, 0, 100) == 50
    )

    record(
        "clamp_lower",
        clamp(-10, 0, 100) == 0
    )

    record(
        "clamp_upper",
        clamp(120, 0, 100) == 100
    )

    record(
        "distance_calculation",
        calculate_distance(
            [0, 0],
            [3, 4]
        ) == 5
    )

    record(
        "minimum_adaptive_alpha",

        math.isclose(
            calculate_adaptive_alpha(0),
            MIN_ALPHA
        )
    )

    record(
        "maximum_adaptive_alpha",

        math.isclose(
            calculate_adaptive_alpha(80),
            MAX_ALPHA
        )
    )

    record(
        "alpha_saturation",

        math.isclose(
            calculate_adaptive_alpha(500),
            MAX_ALPHA
        )
    )

    record(
        "midpoint_adaptive_alpha",

        math.isclose(
            calculate_adaptive_alpha(40),
            0.375
        )
    )

    record(
        "alpha_monotonicity",

        calculate_adaptive_alpha(10)
        < calculate_adaptive_alpha(40)
        < calculate_adaptive_alpha(70)
    )

    record(
        "ema_calculation",

        calculate_ema(
            [200, 100],
            [100, 100],
            0.5
        ) == [150, 100]
    )

    record(
        "ema_alpha_one",

        calculate_ema(
            [200, 300],
            [100, 100],
            1
        ) == [200, 300]
    )

    bounds = {
        "min_x": 100,
        "max_x": 300,
        "min_y": 50,
        "max_y": 200
    }

    record(
        "projection_inside",

        project_origin(
            [200, 100],
            bounds
        ) == [200, 100]
    )

    record(
        "projection_lower_boundary",

        project_origin(
            [20, 10],
            bounds
        ) == [100, 50]
    )

    record(
        "projection_upper_boundary",

        project_origin(
            [500, 400],
            bounds
        ) == [300, 200]
    )

    record(
        "integer_projection",

        project_origin(
            [150.7, 100.2],
            bounds
        ) == [151, 100]
    )

    record(
        "projection_detection",

        projection_required(
            [90, 100],
            bounds
        )
    )

    record(
        "no_projection_required",

        not projection_required(
            [200, 100],
            bounds
        )
    )

    record(
        "positive_metric_reduction",

        calculate_reduction(
            100, 60
        ) == 40
    )

    record(
        "negative_metric_reduction",

        calculate_reduction(
            100, 120
        ) == -20
    )

    record(
        "zero_baseline_handling",

        calculate_reduction(
            0, 0
        ) is None
    )

    record(
        "missing_metric_handling",

        calculate_reduction(
            None, 10
        ) is None
    )

    # Synthetic viewport.
    viewport = {
        "camera_origin": [200, 100],

        "crop_bbox": [
            200, 100, 500, 500
        ],

        "crop_width": 300,

        "crop_height": 400,

        "origin_bounds": bounds
    }

    initialized = smooth_viewport(
        deepcopy(viewport),

        None,

        "adaptive_ema"
    )

    record(
        "segment_initialization",

        initialized["camera_origin"]
        == [200, 100]
    )

    fixed = smooth_viewport(
        deepcopy(viewport),

        [100, 100],

        "fixed_ema"
    )

    record(
        "fixed_ema_viewport",

        fixed["camera_origin"]
        == [115, 100]
    )

    adaptive = smooth_viewport(
        deepcopy(viewport),

        [100, 100],

        "adaptive_ema"
    )

    record(
        "adaptive_ema_viewport",

        adaptive["camera_origin"]
        == [165, 100]
    )

    record(
        "crop_size_preserved",

        adaptive["crop_bbox"]
        == [165, 100, 465, 500]
    )

    record(
        "camera_center_updated",

        adaptive["camera_center"]
        == [315, 300]
    )

    static = smooth_viewport(
        deepcopy(viewport),

        [100, 100],

        "adaptive_ema",

        static_fallback=True
    )

    record(
        "static_viewport_unchanged",

        static["camera_origin"]
        == viewport["camera_origin"]
    )

    # Previous camera position is outside
    # the current frame's feasible region.
    constrained = smooth_viewport(
        deepcopy(viewport),

        [0, 0],

        "fixed_ema"
    )

    record(
        "forced_geometric_projection",

        constrained["camera_origin"]
        == [100, 50]

        and

        constrained["smoothing"][
            "projection_required"
        ]
    )

    record(
        "projection_result_feasible",

        origin_is_valid(
            constrained["camera_origin"],
            bounds
        )
    )

    # Single-point feasible region.
    locked = deepcopy(viewport)

    locked["origin_bounds"] = {
        "min_x": 200,
        "max_x": 200,
        "min_y": 100,
        "max_y": 100
    }

    locked = smooth_viewport(
        locked,

        [0, 0],

        "adaptive_ema"
    )

    record(
        "locked_camera_region",

        locked["camera_origin"]
        == [200, 100]
    )

    return tests

# ==========================================
# 12. AGGREGATE STRATEGY METRICS
# ==========================================

def aggregate_strategy(results, strategy):

    selected = [
        item

        for item in results

        if item["strategy"] == strategy
    ]

    def aggregate_metric(
        comparison_key,
        metric_name
    ):

        records = [
            item[comparison_key][metric_name]
            for item in selected
        ]

        records = [
            record

            for record in records

            if record["sample_count"] > 0
        ]

        count = sum(
            record["sample_count"]
            for record in records
        )

        if count == 0:

            return {
                "sample_count": 0,
                "raw_rms": None,
                "smoothed_rms": None,
                "reduction_percent": None
            }

        raw_rms = math.sqrt(

            sum(
                record["raw_rms"] ** 2
                * record["sample_count"]

                for record in records
            ) / count
        )

        smooth_rms = math.sqrt(

            sum(
                record["smoothed_rms"] ** 2
                * record["sample_count"]

                for record in records
            ) / count
        )

        return {
            "sample_count": count,

            "raw_rms": raw_rms,

            "smoothed_rms": smooth_rms,

            "reduction_percent":
                calculate_reduction(
                    raw_rms,
                    smooth_rms
                )
        }

    metric_names = {
        "speed":
            "speed_pixels_per_second",

        "acceleration":
            "acceleration_pixels_per_second_squared",

        "jerk":
            "jerk_pixels_per_second_cubed"
    }

    statistics = [
        item["smoothing_statistics"]
        for item in selected
    ]

    updates = sum(
        item["ema_updates"]
        for item in statistics
    )

    projections = sum(
        item["projection_count"]
        for item in statistics
    )

    raw_travel = sum(
        item["tracking_viewport_comparison"][
            "camera_travel"
        ]["raw_pixels"]

        for item in selected
    )

    smooth_travel = sum(
        item["tracking_viewport_comparison"][
            "camera_travel"
        ]["smoothed_pixels"]

        for item in selected
    )

    return {
        "strategy": strategy,

        "experiments": len(selected),

        "passed_experiments": sum(
            item["passed"]
            for item in selected
        ),

        "ema_updates": updates,

        "projection_count": projections,

        "projection_rate_percent": (
            projections / updates * 100
        ) if updates else None,

        "changed_positions": sum(
            item["changed_positions"]
            for item in statistics
        ),

        "tracking_viewport_metrics": {

            name: aggregate_metric(
                "tracking_viewport_comparison",
                metric
            )

            for name, metric
            in metric_names.items()
        },

        "all_viewport_metrics": {

            name: aggregate_metric(
                "all_viewport_comparison",
                metric
            )

            for name, metric
            in metric_names.items()
        },

        "tracking_camera_travel": {
            "raw_pixels": raw_travel,

            "smoothed_pixels": smooth_travel,

            "reduction_percent":
                calculate_reduction(
                    raw_travel,
                    smooth_travel
                )
        },

        "average_processing_ms": mean([
            item["processing_seconds"] * 1000
            for item in selected
        ])
    }

# ==========================================
# 13. REAL VIDEO BENCHMARK
# ==========================================

def run_real_benchmark(
    trajectories,
    smoother
):

    results = []

    for strategy in STRATEGIES:

        print("\n" + "=" * 70)

        print(
            f"STRATEGY: {strategy}"
        )

        print("=" * 70)

        for trajectory in trajectories:

            original = deepcopy(trajectory)

            result = smoother.smooth(
                trajectory,
                strategy
            )

            input_unchanged = (
                trajectory == original
            )

            result["input_unchanged"] = (
                input_unchanged
            )

            result["passed"] = (
                result["passed"]
                and input_unchanged
            )

            results.append(result)

            reduction = result[
                "tracking_viewport_comparison"
            ][
                "acceleration_pixels_per_second_squared"
            ][
                "rms_reduction_percent"
            ]

            reduction_text = (

                f"{reduction:.2f}%"

                if reduction is not None

                else "N/A"
            )

            print(
                f"Scene {result['scene_id']} | "
                f"{result['aspect_ratio']} | "
                f"{result['planning_mode']} | "
                f"Acceleration reduction: "
                f"{reduction_text} | "
                f"{'PASS' if result['passed'] else 'FAIL'}"
            )

    return results

# ==========================================
# 14. MAIN EXECUTION
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 70)

    print("CONSTRAINED CAMERA SMOOTHING")

    print("=" * 70)

    offline = run_offline_tests()

    failed_tests = [
        item["test"]

        for item in offline

        if not item["passed"]
    ]

    if failed_tests:

        raise RuntimeError(
            f"Offline tests failed: {failed_tests}"
        )

    if not INPUT_PATH.exists():

        raise FileNotFoundError(
            f"Missing trajectory report: {INPUT_PATH}"
        )

    source = json.loads(
        INPUT_PATH.read_text(
            encoding="utf-8-sig"
        )
    )

    if source["phase"] != "9.7.6.1":

        raise ValueError(
            "Unexpected upstream report phase."
        )

    if not source["summary"][
        "trajectory_generation_passed"
    ]:

        raise ValueError(
            "Upstream trajectory tests failed."
        )

    trajectories = source[
        "trajectory_results"
    ]

    smoother = ConstrainedCameraSmoother()

    results = run_real_benchmark(
        trajectories,
        smoother
    )

    strategy_summaries = {

        strategy: aggregate_strategy(
            results,
            strategy
        )

        for strategy in STRATEGIES
    }

    passed = all(
        item["passed"]
        for item in results
    )

    summary = {
        "offline_tests": len(offline),

        "passed_offline_tests": sum(
            item["passed"]
            for item in offline
        ),

        "source_trajectories":
            len(trajectories),

        "smoothing_strategies":
            len(STRATEGIES),

        "real_smoothing_experiments":
            len(results),

        "passed_real_experiments": sum(
            item["passed"]
            for item in results
        ),

        "total_validation_checks": sum(
            item["validation"]["total_checks"]
            for item in results
        ),

        "passed_validation_checks": sum(
            item["validation"]["passed_checks"]
            for item in results
        ),

        "total_frame_instances": sum(
            item["total_scene_frames"]
            for item in results
        ),

        "total_viewport_instances": sum(
            item["smoothing_statistics"][
                "total_viewport_instances"
            ]
            for item in results
        ),

        "input_immutability_checks": len(results),

        "passed_input_immutability_checks": sum(
            item["input_unchanged"]
            for item in results
        ),

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "constrained_smoothing_passed": passed,

        "layout_hysteresis_applied": False,

        "execution_verified": False,

        "total_benchmark_seconds":
            time.perf_counter() - start
    }

    report = {
        "schema_version": "1.0",

        "phase": "9.7.6.2",

        "source_report": str(INPUT_PATH),

        "configuration": {
            "fixed_alpha": FIXED_ALPHA,

            "minimum_alpha": MIN_ALPHA,

            "maximum_alpha": MAX_ALPHA,

            "displacement_threshold":
                DISPLACEMENT_THRESHOLD
        },

        "summary": summary,

        "offline_tests": offline,

        "strategy_summaries":
            strategy_summaries,

        "smoothing_results": results,

        "limitations": [
            "Containment is evaluated against "
            "predicted bounding boxes.",

            "EMA parameters are provisional.",

            "Integer rounding can introduce jitter.",

            "Geometric projection may reduce "
            "smoothing effectiveness.",

            "Lower RMS is not guaranteed.",

            "Missing geometry is not interpolated.",

            "Layout transitions are unchanged.",

            "Static fallback viewports are excluded "
            "from tracking-only metrics.",

            "No hard velocity or acceleration "
            "limits are enforced.",

            "No actual video rendering is performed."
        ]
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_PATH.write_text(

        json.dumps(
            report,
            indent=4,
            allow_nan=False
        ),

        encoding="utf-8"
    )

    print("\n" + "=" * 70)

    print("SMOOTHING BENCHMARK SUMMARY")

    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nSTRATEGY COMPARISON")

    print(
        json.dumps(
            strategy_summaries,
            indent=4
        )
    )

    print(
        f"\nReport saved: {OUTPUT_PATH}"
    )

    if not passed:

        raise SystemExit(1)

    return report

if __name__ == "__main__":

    main()