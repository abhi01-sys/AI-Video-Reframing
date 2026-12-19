import json
import math
import time

from pathlib import Path
from collections import Counter, defaultdict


# ==========================================
# 1. CONFIGURATION
# ==========================================

OUTPUT_DIR = Path("output")

SMOOTHING_PATH = (
    OUTPUT_DIR / "constrained_camera_smoothing_test.json"
)

HYSTERESIS_PATH = (
    OUTPUT_DIR / "layout_hysteresis_test.json"
)

REPORT_PATH = (
    OUTPUT_DIR / "camera_movement_evaluation.json"
)

SELECTED_PLAN_PATH = (
    OUTPUT_DIR / "final_camera_trajectories.json"
)

DEFAULT_STRATEGY = "fixed_ema"

TRACKING_LAYOUTS = {
    "single_subject",
    "multi_subject",
    "split_screen"
}

MOTION_METRICS = (
    "speed_pixels_per_second",
    "acceleration_pixels_per_second_squared",
    "jerk_pixels_per_second_cubed"
)


# ==========================================
# 2. REPORT LOADING
# ==========================================

def load_report(path, expected_phase, success_key):

    if not path.exists():
        raise FileNotFoundError(path)

    report = json.loads(
        path.read_text(encoding="utf-8-sig")
    )

    if report["phase"] != expected_phase:
        raise ValueError(f"Unexpected phase: {path}")

    if not report["summary"][success_key]:
        raise ValueError(f"Upstream benchmark failed: {path}")

    return report


def experiment_key(result):

    return (
        result["scene_id"],
        result["aspect_ratio"],
        result["planning_mode"],
        tuple(result["selected_objects"])
    )


def index_experiments(results):

    indexed = {}

    for result in results:

        key = experiment_key(result)

        if key in indexed:
            raise ValueError(
                f"Duplicate experiment: {key}"
            )

        indexed[key] = result

    return indexed


# ==========================================
# 3. NUMERICAL UTILITIES
# ==========================================

def percentage(numerator, denominator):

    if denominator == 0:
        return None

    return 100 * numerator / denominator


def reduction_percent(before, after):

    if before is None or after is None or before == 0:
        return None

    return 100 * (before - after) / before


def bbox_area(bbox):

    x1, y1, x2, y2 = bbox

    return max(0, x2 - x1) * max(0, y2 - y1)


def intersection_area(a, b):

    width = max(
        0, min(a[2], b[2]) - max(a[0], b[0])
    )

    height = max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )

    return width * height


def containment(subject, crop):

    area = bbox_area(subject)

    if area <= 0:
        return 0.0

    return intersection_area(subject, crop) / area


def valid_bbox(bbox, width, height):

    if not isinstance(bbox, (list, tuple)):
        return False

    if len(bbox) != 4:
        return False

    if not all(
        type(v) in (int, float)
        and math.isfinite(v)
        for v in bbox
    ):
        return False

    x1, y1, x2, y2 = bbox

    return (
        0 <= x1 < x2 <= width
        and 0 <= y1 < y2 <= height
    )


# ==========================================
# 4. POOLED MOTION STATISTICS
# ==========================================

def pool_motion_statistics(results):
    # Normalize both upstream report formats.
    normalized_results = []

    for result in results:

        # Hysteresis report and synthetic tests
        if "motion_metrics" in result:

            metrics = result["motion_metrics"]

        # Constrained camera smoothing report
        elif "all_viewport_comparison" in result:

            comparison = result["all_viewport_comparison"]

            metrics = {}

            for metric in MOTION_METRICS:
                stats = comparison[metric]

                metrics[metric] = {
                    "sample_count": stats["sample_count"],
                    "rms": stats["smoothed_rms"],
                    "mean": stats["smoothed_mean"],
                    "maximum": stats["smoothed_maximum"]
                }

            metrics["total_camera_travel_pixels"] = (
                comparison["camera_travel"]["smoothed_pixels"]
            )

        else:

            raise ValueError(
                "Unsupported motion statistics schema. "
                f"Available keys: {list(result.keys())}"
            )

        normalized_results.append(metrics)

    # Calculate pooled motion statistics.
    output = {}

    for metric in MOTION_METRICS:

        sample_count = 0
        weighted_square_sum = 0.0
        weighted_mean_sum = 0.0
        maximum = None

        for metrics in normalized_results:

            stats = metrics[metric]

            count = stats["sample_count"]

            if count == 0:
                continue

            sample_count += count

            weighted_square_sum += (
                    count * stats["rms"] ** 2
            )

            weighted_mean_sum += (
                    count * stats["mean"]
            )

            maximum = (
                stats["maximum"]
                if maximum is None
                else max(maximum, stats["maximum"])
            )

        output[metric] = {
            "sample_count": sample_count,

            "rms": (
                math.sqrt(
                    weighted_square_sum / sample_count
                )
                if sample_count else None
            ),

            "mean": (
                weighted_mean_sum / sample_count
                if sample_count else None
            ),

            "maximum": maximum
        }

    output["total_camera_travel_pixels"] = sum(
        metrics["total_camera_travel_pixels"]
        for metrics in normalized_results
    )

    return output

# ==========================================
# 5. INDEPENDENT GEOMETRY AUDIT
# ==========================================

def audit_trajectory(result):

    width = result["source_width"]
    height = result["source_height"]

    frames = result["frames"]

    errors = []

    assignments = 0
    preserved_assignments = 0

    active_frames = 0
    preserved_frames = 0

    missing_frames = 0
    viewport_count = 0

    retained_area_sum = 0.0

    layout_distribution = Counter()

    def error(frame_id, reason):

        errors.append({
            "frame_id": frame_id,
            "reason": reason
        })

    if len(frames) != result["total_scene_frames"]:
        error(None, "Incorrect frame count")

    previous_frame_id = None

    for frame in frames:

        frame_id = frame["frame_id"]

        if (
            previous_frame_id is not None
            and frame_id != previous_frame_id + 1
        ):
            error(frame_id, "Nonconsecutive frame IDs")

        previous_frame_id = frame_id

        layout = frame["layout"]

        layout_distribution[layout] += 1

        selected = frame["selected_objects"]
        boxes = frame["subject_bboxes"]
        viewports = frame["viewports"]

        if selected != result["selected_objects"]:
            error(frame_id, "Selected subjects changed")

        complete_geometry = bool(selected) and all(
            valid_bbox(boxes.get(obj), width, height)
            for obj in selected
        )

        if layout == "none":

            missing_frames += 1

            if viewports:
                error(
                    frame_id,
                    "Inactive frame contains viewports"
                )

            continue

        active_frames += 1

        errors_before = len(errors)

        if not complete_geometry:
            error(frame_id, "Invalid subject geometry")

        assigned_objects = []

        for viewport in viewports:

            viewport_count += 1

            crop = viewport["crop_bbox"]

            if not valid_bbox(crop, width, height):

                error(frame_id, "Invalid crop boundary")
                continue

            if not all(type(v) is int for v in crop):
                error(frame_id, "Noninteger crop")

            retained_area_sum += (
                bbox_area(crop) / (width * height)
            )

            for obj in viewport["object_ids"]:

                assignments += 1

                assigned_objects.append(obj)

                subject = boxes.get(obj)

                if not valid_bbox(
                    subject, width, height
                ):
                    error(
                        frame_id,
                        "Invalid assigned subject"
                    )
                    continue

                score = containment(subject, crop)

                if score >= 1 - 1e-9:
                    preserved_assignments += 1
                else:
                    error(
                        frame_id,
                        f"Subject cropped: {obj}"
                    )

        if Counter(assigned_objects) != Counter(selected):

            error(
                frame_id,
                "Incorrect subject assignment"
            )

        if layout == "fit_with_blur":

            if (
                len(viewports) != 1
                or viewports[0]["crop_bbox"]
                != [0, 0, width, height]
            ):
                error(
                    frame_id,
                    "Invalid full-source fallback"
                )

        elif layout == "split_screen":

            if len(viewports) != 2:
                error(
                    frame_id,
                    "Incorrect split viewport count"
                )

        elif layout in {
            "single_subject", "multi_subject"
        }:

            if len(viewports) != 1:
                error(
                    frame_id,
                    "Incorrect common crop count"
                )

        else:

            error(frame_id, "Unknown layout")

        if len(errors) == errors_before:
            preserved_frames += 1

    return {
        "scene_id": result["scene_id"],

        "aspect_ratio": result["aspect_ratio"],

        "planning_mode": result["planning_mode"],

        "total_frames": len(frames),

        "active_frames": active_frames,

        "missing_frames": missing_frames,

        "preserved_frames": preserved_frames,

        "subject_assignments": assignments,

        "preserved_assignments":
            preserved_assignments,

        "subject_containment_percent": percentage(
            preserved_assignments, assignments
        ),

        "preserved_scene_coverage_percent": percentage(
            preserved_frames, len(frames)
        ),

        "viewport_instances": viewport_count,

        "retained_area_sum": retained_area_sum,

        "mean_viewport_source_area_percent": percentage(
            retained_area_sum, viewport_count
        ),

        "layout_distribution":
            dict(layout_distribution),

        "error_count": len(errors),

        "errors": errors,

        "passed": not errors
    }


# ==========================================
# 6. AGGREGATE GEOMETRY METRICS
# ==========================================

def aggregate_audits(audits):

    total_frames = sum(
        a["total_frames"] for a in audits
    )

    active_frames = sum(
        a["active_frames"] for a in audits
    )

    preserved_frames = sum(
        a["preserved_frames"] for a in audits
    )

    assignments = sum(
        a["subject_assignments"] for a in audits
    )

    preserved_assignments = sum(
        a["preserved_assignments"] for a in audits
    )

    viewports = sum(
        a["viewport_instances"] for a in audits
    )

    retained_area = sum(
        a["retained_area_sum"] for a in audits
    )

    distribution = Counter()

    for audit in audits:

        distribution.update(
            audit["layout_distribution"]
        )

    return {
        "experiments": len(audits),

        "passed_experiments": sum(
            a["passed"] for a in audits
        ),

        "total_frame_instances": total_frames,

        "active_frame_instances": active_frames,

        "missing_frame_instances":
            total_frames - active_frames,

        "preserved_frame_instances": preserved_frames,

        "subject_assignments": assignments,

        "preserved_assignments":
            preserved_assignments,

        "subject_containment_percent": percentage(
            preserved_assignments, assignments
        ),

        "active_frame_preservation_percent": percentage(
            preserved_frames, active_frames
        ),

        "preserved_scene_coverage_percent": percentage(
            preserved_frames, total_frames
        ),

        "fallback_percent": percentage(
            distribution["fit_with_blur"],
            total_frames
        ),

        "mean_viewport_source_area_percent": percentage(
            retained_area, viewports
        ),

        "layout_distribution": dict(distribution),

        "total_geometry_errors": sum(
            a["error_count"] for a in audits
        )
    }


# ==========================================
# 7. SMOOTHING STRATEGY COMPARISON
# ==========================================

def compare_smoothing(report):

    grouped = defaultdict(list)

    for result in report["smoothing_results"]:

        if not result["passed"]:
            raise ValueError(
                "Invalid smoothing experiment"
            )

        grouped[result["strategy"]].append(result)

    required = {"fixed_ema", "adaptive_ema"}

    if not required.issubset(grouped):
        raise ValueError(
            "Required smoothing strategies missing"
        )

    fixed = index_experiments(
        grouped["fixed_ema"]
    )

    adaptive = index_experiments(
        grouped["adaptive_ema"]
    )

    if fixed.keys() != adaptive.keys():
        raise ValueError(
            "Smoothing experiment mismatch"
        )

    # Ensure both strategies use identical layouts
    # and identical subject observations.

    for key in fixed:

        a = fixed[key]
        b = adaptive[key]

        if len(a["frames"]) != len(b["frames"]):
            raise ValueError(
                "Smoothing frame count mismatch"
            )

        for fa, fb in zip(a["frames"], b["frames"]):

            for field in (
                "frame_id",
                "layout",
                "arrangement",
                "selected_objects",
                "subject_bboxes"
            ):

                if fa[field] != fb[field]:
                    raise ValueError(
                        f"Unmatched smoothing input: {field}"
                    )

    summaries = {}

    for strategy, results in grouped.items():

        audits = [
            audit_trajectory(result)
            for result in results
        ]

        summaries[strategy] = {
            "motion": pool_motion_statistics(results),

            "geometry": aggregate_audits(audits)
        }

    fixed_motion = summaries["fixed_ema"]["motion"]

    adaptive_motion = summaries["adaptive_ema"]["motion"]

    comparison = {}

    for metric in MOTION_METRICS:

        a = fixed_motion[metric]
        b = adaptive_motion[metric]

        comparison[metric] = {
            "fixed_ema_rms": a["rms"],

            "adaptive_ema_rms": b["rms"],

            "equal_sample_count": (
                a["sample_count"] == b["sample_count"]
            ),

            "fixed_reduction_relative_to_adaptive": (
                reduction_percent(b["rms"], a["rms"])
            )
        }

    return {
        "matched_experiments": len(fixed),

        "strategy_summaries": summaries,

        "direct_comparison": comparison
    }


# ==========================================
# 8. HYSTERESIS CONFIGURATION SELECTION
# ==========================================

def select_confirmation_window(report):

    grouped = defaultdict(list)

    for result in report["hysteresis_results"]:

        grouped[
            result["confirmation_frames"]
        ].append(result)

    if 1 not in grouped:
        raise ValueError("Identity baseline missing")

    baseline = index_experiments(grouped[1])

    candidates = []

    for window, results in sorted(grouped.items()):

        indexed = index_experiments(results)

        if indexed.keys() != baseline.keys():
            raise ValueError(
                "Hysteresis experiment mismatch"
            )

        for key in baseline:

            a = baseline[key]["frames"]
            b = indexed[key]["frames"]

            if len(a) != len(b):
                raise ValueError("Frame count mismatch")

            for fa, fb in zip(a, b):

                for field in (
                    "frame_id",
                    "selected_objects",
                    "subject_bboxes"
                ):

                    if fa[field] != fb[field]:
                        raise ValueError(
                            "Hysteresis input mismatch"
                        )

        audits = [
            audit_trajectory(result)
            for result in results
        ]

        geometry = aggregate_audits(audits)

        visible_switches = sum(
            r["stabilized_visible_switches"]
            for r in results
        )

        total_switches = sum(
            r["stabilized_layout_switches"]
            for r in results
        )

        extra_fallback = sum(
            r["additional_fallback_frames"]
            for r in results
        )

        eligible = (
            all(r["passed"] for r in results)
            and geometry["total_geometry_errors"] == 0
            and geometry["subject_containment_percent"]
            == 100
        )

        candidates.append({
            "confirmation_frames": window,

            "eligible": eligible,

            "visible_switches": visible_switches,

            "total_switches": total_switches,

            "additional_fallback_frames":
                extra_fallback,

            "geometry": geometry,

            "motion": pool_motion_statistics(results)
        })

    eligible_candidates = [
        c for c in candidates if c["eligible"]
    ]

    if not eligible_candidates:
        raise RuntimeError(
            "No safe hysteresis configuration"
        )

    # Lexicographic optimization:
    # 1. Minimize visible layout switches.
    # 2. Minimize total layout switches.
    # 3. Minimize additional fallback frames.
    # 4. Prefer the shorter confirmation window.

    best = min(
        eligible_candidates,

        key=lambda c: (
            c["visible_switches"],
            c["total_switches"],
            c["additional_fallback_frames"],
            c["confirmation_frames"]
        )
    )

    selected_results = grouped[
        best["confirmation_frames"]
    ]

    return best, candidates, selected_results


# ==========================================
# 9. ASPECT RATIO AND MODE ANALYSIS
# ==========================================

def summarize_groups(results, field):

    grouped = defaultdict(list)

    for result in results:

        grouped[result[field]].append(result)

    summaries = {}

    for name, items in grouped.items():

        audits = [
            audit_trajectory(item)
            for item in items
        ]

        summaries[name] = {
            "geometry": aggregate_audits(audits),

            "motion": pool_motion_statistics(items),

            "layout_switches": sum(
                r["stabilized_layout_switches"]
                for r in items
            ),

            "visible_layout_switches": sum(
                r["stabilized_visible_switches"]
                for r in items
            )
        }

    return summaries


# ==========================================
# 10. OFFLINE TESTS
# ==========================================

def run_offline_tests():

    tests = {
        "bbox_area": (
            bbox_area([0, 0, 10, 10]) == 100
        ),

        "full_containment": (
            containment(
                [10, 10, 20, 20],
                [0, 0, 30, 30]
            ) == 1
        ),

        "partial_containment": (
            containment(
                [0, 0, 10, 10],
                [0, 0, 5, 10]
            ) == 0.5
        ),

        "zero_containment": (
            containment(
                [0, 0, 10, 10],
                [20, 20, 30, 30]
            ) == 0
        ),

        "valid_boundary": (
            valid_bbox(
                [0, 0, 1920, 1140],
                1920, 1140
            )
        ),

        "invalid_boundary": (
            not valid_bbox(
                [-1, 0, 1920, 1140],
                1920, 1140
            )
        ),

        "zero_area_bbox": (
            not valid_bbox(
                [0, 0, 0, 100],
                1920, 1140
            )
        ),

        "percentage": (
            percentage(25, 100) == 25
        ),

        "zero_denominator": (
            percentage(0, 0) is None
        ),

        "reduction": (
            reduction_percent(100, 75) == 25
        ),

        "zero_baseline": (
            reduction_percent(0, 0) is None
        )
    }

    synthetic = []

    for count, rms in [(2, 3), (6, 5)]:

        stats = {
            metric: {
                "sample_count": count,
                "rms": rms,
                "mean": rms,
                "maximum": rms
            }
            for metric in MOTION_METRICS
        }

        stats["total_camera_travel_pixels"] = 10

        synthetic.append({
            "motion_metrics": stats
        })

    pooled = pool_motion_statistics(synthetic)

    tests["weighted_rms"] = math.isclose(
        pooled[MOTION_METRICS[0]]["rms"],
        math.sqrt(21)
    )

    tests["pooled_sample_count"] = (
        pooled[MOTION_METRICS[0]]["sample_count"] == 8
    )

    tests["pooled_travel"] = (
        pooled["total_camera_travel_pixels"] == 20
    )

    for name, passed in tests.items():

        print(
            f"{name}: {'PASS' if passed else 'FAIL'}"
        )

    return tests


# ==========================================
# 11. MAIN EVALUATION
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 65)
    print("COMPREHENSIVE CAMERA MOVEMENT EVALUATION")
    print("=" * 65)

    tests = run_offline_tests()

    if not all(tests.values()):
        raise RuntimeError("Offline tests failed")

    smoothing = load_report(
        SMOOTHING_PATH,
        "9.7.6.2",
        "constrained_smoothing_passed"
    )

    hysteresis = load_report(
        HYSTERESIS_PATH,
        "9.7.6.3",
        "layout_hysteresis_passed"
    )

    if (
        hysteresis["configuration"]["smoothing_strategy"]
        != DEFAULT_STRATEGY
    ):
        raise ValueError(
            "Unexpected upstream smoothing strategy"
        )

    smoothing_comparison = compare_smoothing(
        smoothing
    )

    best, candidates, selected = (
        select_confirmation_window(hysteresis)
    )

    # Match the identity baseline to fixed EMA.

    fixed_results = index_experiments([
        r for r in smoothing["smoothing_results"]
        if r["strategy"] == DEFAULT_STRATEGY
    ])

    identity_results = index_experiments([
        r for r in hysteresis["hysteresis_results"]
        if r["confirmation_frames"] == 1
    ])

    if fixed_results.keys() != identity_results.keys():
        raise ValueError(
            "Cross-stage experiment mismatch"
        )

    identity_checks = 0

    for key, result in fixed_results.items():

        raw_frames = result["frames"]

        final_frames = identity_results[key]["frames"]

        if len(raw_frames) != len(final_frames):
            raise ValueError(
                "Cross-stage frame count mismatch"
            )

        for a, b in zip(raw_frames, final_frames):

            for field in (
                "frame_id",
                "layout",
                "arrangement",
                "selected_objects",
                "subject_bboxes"
            ):

                if a[field] != b[field]:
                    raise ValueError(
                        f"Cross-stage mismatch: {field}"
                    )

            crops_a = [
                (v["object_ids"], v["crop_bbox"])
                for v in a["viewports"]
            ]

            crops_b = [
                (v["object_ids"], v["crop_bbox"])
                for v in b["viewports"]
            ]

            if crops_a != crops_b:
                raise ValueError(
                    "Identity baseline modified crops"
                )

            identity_checks += 1

    audits = [
        audit_trajectory(result)
        for result in selected
    ]

    final_geometry = aggregate_audits(audits)

    final_motion = pool_motion_statistics(selected)

    ratio_summaries = summarize_groups(
        selected, "aspect_ratio"
    )

    mode_summaries = summarize_groups(
        selected, "planning_mode"
    )

    passed = (
        all(tests.values())
        and all(a["passed"] for a in audits)
        and final_geometry["total_geometry_errors"] == 0
        and final_geometry["subject_containment_percent"]
        == 100
    )

    configuration = {
        "smoothing_strategy": DEFAULT_STRATEGY,

        "confirmation_frames":
            best["confirmation_frames"],

        "selection_policy": (
            "Minimize visible switches, total switches, "
            "additional fallback frames, and window size"
        )
    }

    summary = {
        "offline_tests": len(tests),

        "passed_offline_tests": sum(tests.values()),

        "matched_smoothing_experiments":
            smoothing_comparison["matched_experiments"],

        "hysteresis_configurations": len(candidates),

        "cross_stage_identity_checks": identity_checks,

        "final_trajectory_experiments": len(selected),

        "passed_final_trajectories": sum(
            a["passed"] for a in audits
        ),

        "total_frame_instances":
            final_geometry["total_frame_instances"],

        "active_frame_instances":
            final_geometry["active_frame_instances"],

        "missing_frame_instances":
            final_geometry["missing_frame_instances"],

        "subject_containment_percent":
            final_geometry["subject_containment_percent"],

        "preserved_scene_coverage_percent":
            final_geometry[
                "preserved_scene_coverage_percent"
            ],

        "geometry_errors":
            final_geometry["total_geometry_errors"],

        "selected_confirmation_window":
            best["confirmation_frames"],

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "camera_movement_evaluation_passed": passed,

        "ready_for_context_preservation": passed,

        "execution_verified": False,

        "processing_seconds":
            time.perf_counter() - start
    }

    report = {
        "schema_version": "1.0",

        "phase": "9.7.6.4",

        "summary": summary,

        "selected_configuration": configuration,

        "offline_tests": tests,

        "upstream_summaries": {
            "smoothing": smoothing["summary"],
            "hysteresis": hysteresis["summary"]
        },

        "smoothing_comparison": smoothing_comparison,

        "hysteresis_comparison": candidates,

        "final_geometry": final_geometry,

        "final_motion": final_motion,

        "aspect_ratio_summaries": ratio_summaries,

        "planning_mode_summaries": mode_summaries,

        "trajectory_audits": audits,

        "limitations": [
            "Evaluation uses one source video.",

            "Experiments contain repeated source frames.",

            "Containment is based on detected bounding boxes.",

            "Pooled motion includes static fallback samples.",

            "Motion derivatives exclude segment discontinuities.",

            "Viewport area is not unique combined source area.",

            "Fixed EMA is retained from the previous benchmark.",

            "No human perceptual quality assessment.",

            "No actual video rendering is verified."
        ]
    }

    OUTPUT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    REPORT_PATH.write_text(
        json.dumps(
            report,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    if passed:

        final_plan = {
            "schema_version": "1.0",

            "phase": "9.7.6.4",

            "artifact_type":
                "camera_trajectory_experiment_bank",

            "configuration": configuration,

            "trajectory_count": len(selected),

            "execution_verified": False,

            "trajectories": selected
        }

        SELECTED_PLAN_PATH.write_text(
            json.dumps(
                final_plan,
                indent=2,
                allow_nan=False
            ),
            encoding="utf-8"
        )

    print("\n" + "=" * 65)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 65)

    print(json.dumps(summary, indent=4))

    print("\nSELECTED CONFIGURATION")

    print(json.dumps(configuration, indent=4))

    print(f"\nReport saved: {REPORT_PATH}")

    if passed:
        print(f"Trajectories saved: {SELECTED_PLAN_PATH}")
    else:
        raise SystemExit(1)


if __name__ == "__main__":

    main()