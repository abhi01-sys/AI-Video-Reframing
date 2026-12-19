import json
import math
import time

from copy import deepcopy
from pathlib import Path
from collections import Counter

from src.agent.camera_trajectory_generator import (
    calculate_origin_bounds,
    contains_bbox,
    attach_camera_motion,
    validate_trajectory,
    summarize_motion
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

INPUT_PATH = Path(
    "output/constrained_camera_smoothing_test.json"
)

OUTPUT_PATH = Path(
    "output/layout_hysteresis_test.json"
)

CONFIRMATION_WINDOWS = (1, 3, 5, 8)

DEFAULT_WINDOW = 5

SMOOTHING_STRATEGY = "fixed_ema"

TRACKING_LAYOUTS = {
    "single_subject",
    "multi_subject",
    "split_screen"
}


# ==========================================
# 2. LAYOUT SIGNATURE
# ==========================================

def layout_signature(frame):

    return (
        frame["layout"],
        frame["arrangement"]
    )


def count_layout_switches(frames):

    return sum(
        layout_signature(frames[i])
        != layout_signature(frames[i - 1])

        for i in range(1, len(frames))
    )


def count_visible_switches(frames):

    return sum(
        frames[i]["layout"] != "none"

        and frames[i - 1]["layout"] != "none"

        and layout_signature(frames[i])
        != layout_signature(frames[i - 1])

        for i in range(1, len(frames))
    )


def reduction_percent(before, after):

    if before == 0:
        return None

    return 100 * (before - after) / before


# ==========================================
# 3. SUBJECT GEOMETRY VALIDATION
# ==========================================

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

        and

        0 <= y1 < y2 <= height
    )


def complete_geometry(frame, width, height):

    selected = frame["selected_objects"]

    if not selected:
        return False

    return all(
        valid_bbox(
            frame["subject_bboxes"].get(obj),
            width,
            height
        )

        for obj in selected
    )


def enclosing_bbox(bboxes):

    return [
        min(b[0] for b in bboxes),
        min(b[1] for b in bboxes),
        max(b[2] for b in bboxes),
        max(b[3] for b in bboxes)
    ]


# ==========================================
# 4. SAFE FALLBACK GENERATION
# ==========================================

def build_safe_fallback(
    frame,
    width,
    height,
    reason
):

    result = deepcopy(frame)

    if not complete_geometry(
        frame, width, height
    ):

        result["layout"] = "none"
        result["arrangement"] = None
        result["viewports"] = []
        result["reason"] = (
            "Missing or invalid geometry."
        )

        return result

    selected = frame["selected_objects"]

    required = enclosing_bbox([
        frame["subject_bboxes"][obj]
        for obj in selected
    ])

    bounds = calculate_origin_bounds(
        required,
        width,
        height,
        width,
        height
    )

    result["layout"] = "fit_with_blur"

    result["arrangement"] = None

    result["reason"] = reason

    result["viewports"] = [{
        "viewport_id": "main",

        "object_ids": list(selected),

        "crop_bbox": [
            0, 0, width, height
        ],

        "required_bbox": required,

        "crop_width": width,

        "crop_height": height,

        "camera_origin": [0, 0],

        "camera_center": [
            width / 2,
            height / 2
        ],

        "origin_bounds": bounds,

        "horizontal_movement_range": 0,

        "vertical_movement_range": 0,

        "velocity": None,

        "speed": None,

        "acceleration": None,

        "acceleration_magnitude": None,

        "jerk": None,

        "jerk_magnitude": None,

        "segment_id": None
    }]

    return result


# ==========================================
# 5. HYSTERESIS STATE MACHINE
# ==========================================

class LayoutHysteresis:

    def __init__(
        self,
        confirmation_frames=DEFAULT_WINDOW
    ):

        if (
            type(confirmation_frames) is not int
            or confirmation_frames < 1
        ):
            raise ValueError(
                "Invalid confirmation window."
            )

        self.confirmation_frames = (
            confirmation_frames
        )

        self.reset()

    def reset(self):

        self.active_signature = None

        self.pending_signature = None

        self.pending_count = 0

    def clear_pending(self):

        self.pending_signature = None

        self.pending_count = 0

    def process_frame(
        self,
        frame,
        width,
        height
    ):

        proposed = layout_signature(frame)

        previous = self.active_signature

        # Missing evidence always takes priority.
        if (
            frame["layout"] == "none"

            or not complete_geometry(
                frame, width, height
            )
        ):

            output = build_safe_fallback(
                frame,
                width,
                height,
                "Missing geometry."
            )

            output["layout"] = "none"
            output["arrangement"] = None
            output["viewports"] = []

            self.reset()

            action = "missing_geometry_reset"

        # Initialize a new continuous segment.
        elif self.active_signature is None:

            output = deepcopy(frame)

            self.active_signature = proposed

            self.clear_pending()

            action = "initialize"

        # Window 1 is the identity baseline.
        elif self.confirmation_frames == 1:

            output = deepcopy(frame)

            self.active_signature = proposed

            self.clear_pending()

            action = "immediate_baseline"

        # Existing layout remains unchanged.
        elif proposed == self.active_signature:

            output = deepcopy(frame)

            self.clear_pending()

            action = "retain_layout"

        # Upstream planner requests fallback.
        elif frame["layout"] == "fit_with_blur":

            output = deepcopy(frame)

            self.active_signature = proposed

            self.clear_pending()

            action = "immediate_safe_fallback"

        # Confirm a new tracking layout.
        elif frame["layout"] in TRACKING_LAYOUTS:

            if proposed == self.pending_signature:

                self.pending_count += 1

            else:

                self.pending_signature = proposed

                self.pending_count = 1

            if (
                self.pending_count
                >= self.confirmation_frames
            ):

                output = deepcopy(frame)

                self.active_signature = proposed

                self.clear_pending()

                action = "confirmed_transition"

            else:

                output = build_safe_fallback(
                    frame,
                    width,
                    height,
                    "Waiting for layout confirmation."
                )

                self.active_signature = (
                    layout_signature(output)
                )

                action = "confirmation_wait"

        else:

            raise ValueError(
                f"Unsupported layout: {proposed}"
            )

        output["hysteresis"] = {
            "proposed_layout": proposed[0],

            "proposed_arrangement": proposed[1],

            "previous_signature": (
                list(previous)
                if previous is not None
                else None
            ),

            "confirmation_frames":
                self.confirmation_frames,

            "pending_count": self.pending_count,

            "action": action,

            "layout_modified": (
                layout_signature(output)
                != proposed
            )
        }

        return output

    def stabilize(self, trajectory):

        if not trajectory["passed"]:

            raise ValueError(
                "Upstream trajectory failed."
            )

        self.reset()

        width = trajectory["source_width"]
        height = trajectory["source_height"]
        fps = trajectory["fps"]

        raw_frames = trajectory["frames"]

        output_frames = []

        previous_frame_id = None

        for frame in raw_frames:

            frame_id = frame["frame_id"]

            # Do not carry state across frame gaps.
            if (
                previous_frame_id is not None

                and frame_id != previous_frame_id + 1
            ):

                self.reset()

            output_frames.append(
                self.process_frame(
                    frame,
                    width,
                    height
                )
            )

            previous_frame_id = frame_id

        # Recalculate segment IDs and derivatives
        # after modifying layout transitions.
        segments = attach_camera_motion(
            output_frames,
            fps
        )

        validation = validate_stabilized_frames(
            trajectory,
            output_frames
        )

        raw_switches = count_layout_switches(
            raw_frames
        )

        final_switches = count_layout_switches(
            output_frames
        )

        raw_visible = count_visible_switches(
            raw_frames
        )

        final_visible = count_visible_switches(
            output_frames
        )

        raw_distribution = Counter(
            f["layout"] for f in raw_frames
        )

        final_distribution = Counter(
            f["layout"] for f in output_frames
        )

        modified_frames = sum(
            f["hysteresis"]["layout_modified"]
            for f in output_frames
        )

        return {
            "scene_id": trajectory["scene_id"],

            "selected_objects":
                trajectory["selected_objects"],

            "aspect_ratio":
                trajectory["aspect_ratio"],

            "planning_mode":
                trajectory["planning_mode"],

            "source_width": width,

            "source_height": height,

            "fps": fps,

            "confirmation_frames":
                self.confirmation_frames,

            "total_scene_frames":
                len(output_frames),

            "continuous_segments": segments,

            "original_layout_switches":
                raw_switches,

            "stabilized_layout_switches":
                final_switches,

            "switch_reduction_percent":
                reduction_percent(
                    raw_switches,
                    final_switches
                ),

            "original_visible_switches":
                raw_visible,

            "stabilized_visible_switches":
                final_visible,

            "visible_switch_reduction_percent":
                reduction_percent(
                    raw_visible,
                    final_visible
                ),

            "modified_frames": modified_frames,

            "additional_fallback_frames": (
                final_distribution["fit_with_blur"]
                - raw_distribution["fit_with_blur"]
            ),

            "original_layout_distribution":
                dict(raw_distribution),

            "stabilized_layout_distribution":
                dict(final_distribution),

            "action_distribution": dict(Counter(
                f["hysteresis"]["action"]
                for f in output_frames
            )),

            "motion_metrics":
                summarize_motion(
                    output_frames,
                    fps
                ),

            "validation": validation,

            "passed": validation["passed"],

            "layout_hysteresis_applied": True,

            "execution_verified": False,

            "frames": output_frames
        }


# ==========================================
# 6. GEOMETRIC AND TEMPORAL VALIDATION
# ==========================================

def validate_stabilized_frames(
    trajectory,
    output_frames
):

    original = trajectory["frames"]

    width = trajectory["source_width"]
    height = trajectory["source_height"]
    fps = trajectory["fps"]

    errors = []

    total_checks = 0
    passed_checks = 0

    def check(condition, name, frame_id=None):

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
        len(original) == len(output_frames),
        "frame_count_preserved"
    )

    for raw, final in zip(
        original,
        output_frames
    ):

        frame_id = raw["frame_id"]

        check(
            frame_id == final["frame_id"],
            "frame_id_preserved",
            frame_id
        )

        check(
            raw["selected_objects"]
            == final["selected_objects"],
            "selected_objects_preserved",
            frame_id
        )

        check(
            raw["subject_bboxes"]
            == final["subject_bboxes"],
            "subject_geometry_preserved",
            frame_id
        )

        check(
            raw["timestamp"] == final["timestamp"],
            "timestamp_preserved",
            frame_id
        )

        if raw["layout"] == "none":

            check(
                final["layout"] == "none"

                and not final["viewports"],

                "missing_geometry_preserved",
                frame_id
            )

        if raw["layout"] == "fit_with_blur":

            check(
                final["layout"] == "fit_with_blur",
                "safe_fallback_preserved",
                frame_id
            )

        if final["layout"] != "none":

            check(
                complete_geometry(
                    final,
                    width,
                    height
                ),
                "complete_subject_geometry",
                frame_id
            )

            assigned = []

            for viewport in final["viewports"]:

                crop = viewport["crop_bbox"]

                check(
                    valid_bbox(
                        crop,
                        width,
                        height
                    ),
                    "valid_crop_boundaries",
                    frame_id
                )

                check(
                    all(
                        type(v) is int
                        for v in crop
                    ),
                    "integer_crop",
                    frame_id
                )

                for obj in viewport["object_ids"]:

                    assigned.append(obj)

                    check(
                        obj in final["selected_objects"],
                        "known_subject_assignment",
                        frame_id
                    )

                    bbox = final[
                        "subject_bboxes"
                    ].get(obj)

                    check(
                        bbox is not None
                        and contains_bbox(crop, bbox),

                        "subject_containment",
                        frame_id
                    )

            check(
                Counter(assigned)
                == Counter(
                    final["selected_objects"]
                ),
                "complete_subject_assignment",
                frame_id
            )

        if final["layout"] == "fit_with_blur":

            check(
                len(final["viewports"]) == 1

                and final["viewports"][0][
                    "crop_bbox"
                ] == [0, 0, width, height],

                "full_source_fallback",
                frame_id
            )

        if final["layout"] in TRACKING_LAYOUTS:

            check(
                layout_signature(final)
                == layout_signature(raw),

                "no_unverified_tracking_layout",
                frame_id
            )

            raw_crops = [
                v["crop_bbox"]
                for v in raw["viewports"]
            ]

            final_crops = [
                v["crop_bbox"]
                for v in final["viewports"]
            ]

            check(
                raw_crops == final_crops,

                "verified_smoothed_crops_preserved",
                frame_id
            )

    motion_validation = validate_trajectory(
        output_frames,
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
# 7. OFFLINE TESTS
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

    def simulate(sequence, window):

        machine = LayoutHysteresis(window)

        outputs = []

        for i, symbol in enumerate(sequence):

            layouts = {
                "C": "single_subject",
                "B": "fit_with_blur",
                "N": "none",
                "M": "multi_subject",
                "T": "split_screen",
                "S": "split_screen"
            }

            arrangements = {
                "T": "top_bottom",
                "S": "side_by_side"
            }

            frame = {
                "frame_id": i,

                "layout": layouts[symbol],

                "arrangement":
                    arrangements.get(symbol),

                "selected_objects": ["A"],

                "subject_bboxes": {
                    "A": (
                        None if symbol == "N"
                        else [100, 100, 300, 400]
                    )
                },

                "viewports": []
            }

            result = machine.process_frame(
                frame,
                1920,
                1140
            )

            reverse = {
                "single_subject": "C",
                "fit_with_blur": "B",
                "none": "N",
                "multi_subject": "M"
            }

            if result["layout"] == "split_screen":

                value = (
                    "T"

                    if result["arrangement"]
                    == "top_bottom"

                    else "S"
                )

            else:

                value = reverse[result["layout"]]

            outputs.append(value)

        return "".join(outputs)

    cases = [
        ("identity_baseline",
         "CBCBCC", 1, "CBCBCC"),

        ("stable_crop",
         "CCCCC", 3, "CCCCC"),

        ("stable_fallback",
         "BBBBB", 3, "BBBBB"),

        ("immediate_fallback",
         "CCB", 5, "CCB"),

        ("three_frame_confirmation",
         "BCCC", 3, "BBBC"),

        ("five_frame_confirmation",
         "BCCCCC", 5, "BBBBBC"),

        ("short_crop_run_suppressed",
         "BCCB", 3, "BBBB"),

        ("confirmation_reset",
         "BCCBCCC", 3, "BBBBBBC"),

        ("missing_geometry_reset",
         "CBNC", 3, "CBNC"),

        ("missing_during_confirmation",
         "BCCNC", 3, "BBBNC"),

        ("split_arrangement_confirmation",
         "TSSS", 3, "TBBS"),

        ("split_arrangement_interruption",
         "TST", 3, "TBB"),

        ("multi_subject_confirmation",
         "BMMM", 3, "BBBM"),

        ("single_to_multi",
         "CMMM", 3, "CBBM"),

        ("eight_frame_confirmation",
         "BCCCCCCCC", 8, "BBBBBBBBC"),

        ("empty_sequence",
         "", 3, ""),

        ("all_missing",
         "NNNN", 3, "NNNN")
    ]

    for name, sequence, window, expected in cases:

        record(
            name,
            simulate(sequence, window) == expected
        )

    record(
        "valid_bbox",
        valid_bbox(
            [0, 0, 100, 100],
            1920,
            1140
        )
    )

    record(
        "invalid_bbox",
        not valid_bbox(
            [-10, 0, 100, 100],
            1920,
            1140
        )
    )

    record(
        "enclosing_bbox",
        enclosing_bbox([
            [10, 20, 100, 200],
            [50, 10, 150, 250]
        ]) == [10, 10, 150, 250]
    )

    record(
        "reduction_calculation",
        reduction_percent(10, 4) == 60
    )

    record(
        "zero_switch_baseline",
        reduction_percent(0, 0) is None
    )

    for invalid in (0, -1, 2.5, True):

        try:

            LayoutHysteresis(invalid)

            passed = False

        except ValueError:

            passed = True

        record(
            f"invalid_window_{invalid}",
            passed
        )

    return tests


# ==========================================
# 8. AGGREGATE BENCHMARK METRICS
# ==========================================

def aggregate_window(results, window):

    selected = [
        r for r in results

        if r["confirmation_frames"] == window
    ]

    raw_switches = sum(
        r["original_layout_switches"]
        for r in selected
    )

    final_switches = sum(
        r["stabilized_layout_switches"]
        for r in selected
    )

    raw_visible = sum(
        r["original_visible_switches"]
        for r in selected
    )

    final_visible = sum(
        r["stabilized_visible_switches"]
        for r in selected
    )

    frames = sum(
        r["total_scene_frames"]
        for r in selected
    )

    extra_fallback = sum(
        r["additional_fallback_frames"]
        for r in selected
    )

    distribution = Counter()

    for result in selected:

        distribution.update(
            result[
                "stabilized_layout_distribution"
            ]
        )

    return {
        "confirmation_frames": window,

        "experiments": len(selected),

        "passed_experiments": sum(
            r["passed"] for r in selected
        ),

        "frame_instances": frames,

        "original_switches": raw_switches,

        "stabilized_switches": final_switches,

        "switch_reduction_percent":
            reduction_percent(
                raw_switches,
                final_switches
            ),

        "original_visible_switches":
            raw_visible,

        "stabilized_visible_switches":
            final_visible,

        "visible_switch_reduction_percent":
            reduction_percent(
                raw_visible,
                final_visible
            ),

        "modified_frames": sum(
            r["modified_frames"]
            for r in selected
        ),

        "additional_fallback_frames":
            extra_fallback,

        "additional_fallback_percent": (
            100 * extra_fallback / frames
            if frames else 0
        ),

        "layout_distribution":
            dict(distribution),

        "average_processing_ms": (
            sum(
                r["processing_seconds"]
                for r in selected
            ) * 1000 / len(selected)

            if selected else None
        )
    }


# ==========================================
# 9. MAIN BENCHMARK
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 65)
    print("LAYOUT HYSTERESIS BENCHMARK")
    print("=" * 65)

    offline = run_offline_tests()

    if not all(t["passed"] for t in offline):

        raise RuntimeError(
            "Offline hysteresis tests failed."
        )

    source = json.loads(
        INPUT_PATH.read_text(
            encoding="utf-8-sig"
        )
    )

    if source["phase"] != "9.7.6.2":

        raise ValueError(
            "Unexpected upstream report."
        )

    if not source["summary"][
        "constrained_smoothing_passed"
    ]:

        raise ValueError(
            "Upstream smoothing failed."
        )

    trajectories = [
        result

        for result in source["smoothing_results"]

        if result["strategy"]
        == SMOOTHING_STRATEGY
    ]

    if not trajectories:

        raise ValueError(
            "No matching trajectories."
        )

    results = []

    for window in CONFIRMATION_WINDOWS:

        print(
            f"\nCONFIRMATION WINDOW: {window}"
        )

        machine = LayoutHysteresis(window)

        for trajectory in trajectories:

            experiment_start = time.perf_counter()

            original = deepcopy(trajectory)

            result = machine.stabilize(
                trajectory
            )

            result["input_unchanged"] = (
                original == trajectory
            )

            result["passed"] = (
                result["passed"]
                and result["input_unchanged"]
            )

            # Window 1 must preserve the
            # original layout sequence.
            if window == 1:

                identity = all(
                    layout_signature(a)
                    == layout_signature(b)

                    for a, b in zip(
                        trajectory["frames"],
                        result["frames"]
                    )
                )

                result["identity_baseline_passed"] = (
                    identity
                )

                result["passed"] = (
                    result["passed"] and identity
                )

            result["processing_seconds"] = (
                time.perf_counter()
                - experiment_start
            )

            results.append(result)

            print(
                f"Scene {result['scene_id']} | "
                f"{result['aspect_ratio']} | "
                f"{result['planning_mode']} | "
                f"Switches: "
                f"{result['original_layout_switches']}"
                f" -> "
                f"{result['stabilized_layout_switches']} | "
                f"Extra fallback: "
                f"{result['additional_fallback_frames']} | "
                f"{'PASS' if result['passed'] else 'FAIL'}"
            )

    window_summaries = {
        str(window): aggregate_window(
            results,
            window
        )

        for window in CONFIRMATION_WINDOWS
    }

    passed = all(
        result["passed"]
        for result in results
    )

    summary = {
        "offline_tests": len(offline),

        "passed_offline_tests": sum(
            t["passed"] for t in offline
        ),

        "source_trajectories":
            len(trajectories),

        "confirmation_windows":
            len(CONFIRMATION_WINDOWS),

        "real_experiments": len(results),

        "passed_real_experiments": sum(
            r["passed"] for r in results
        ),

        "total_frame_instances": sum(
            r["total_scene_frames"]
            for r in results
        ),

        "total_validation_checks": sum(
            r["validation"]["total_checks"]
            for r in results
        ),

        "passed_validation_checks": sum(
            r["validation"]["passed_checks"]
            for r in results
        ),

        "identity_baseline_checks":
            len(trajectories),

        "passed_identity_baseline_checks": sum(
            r.get("identity_baseline_passed", False)
            for r in results
        ),

        "input_immutability_checks":
            len(results),

        "passed_input_immutability_checks": sum(
            r["input_unchanged"]
            for r in results
        ),

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "layout_hysteresis_passed": passed,

        "execution_verified": False,

        "total_benchmark_seconds":
            time.perf_counter() - start
    }

    report = {
        "schema_version": "1.0",

        "phase": "9.7.6.3",

        "source_report": str(INPUT_PATH),

        "configuration": {
            "smoothing_strategy":
                SMOOTHING_STRATEGY,

            "confirmation_windows":
                list(CONFIRMATION_WINDOWS),

            "provisional_default_window":
                DEFAULT_WINDOW
        },

        "summary": summary,

        "offline_tests": offline,

        "window_summaries": window_summaries,

        "hysteresis_results": results,

        "limitations": [
            "Only upstream proposed tracking layouts "
            "are considered.",

            "Previous crops are not reused when "
            "their current feasibility is unknown.",

            "Waiting frames use full-source fallback.",

            "A larger confirmation window may "
            "increase fallback usage.",

            "Layout switch reduction is not guaranteed.",

            "Missing subject geometry is not recovered.",

            "Camera smoothing is not rerun after "
            "layout stabilization.",

            "No crossfade or visual transition "
            "rendering is performed.",

            "No actual video rendering is verified."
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

    print("\n" + "=" * 65)
    print("BENCHMARK SUMMARY")
    print("=" * 65)

    print(json.dumps(summary, indent=4))

    print("\nWINDOW COMPARISON")

    print(
        json.dumps(
            window_summaries,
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