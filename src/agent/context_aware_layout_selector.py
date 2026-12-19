import json
import math
import time

from pathlib import Path
from collections import defaultdict, Counter
from copy import deepcopy
from statistics import mean

from .background_blur_planner import build_blur_plan
from .context_preservation import (
    ContextPreservationEngine,
    calculate_retention,
    valid_bbox
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

OUTPUT = Path("output")

TRAJECTORY_PATH = OUTPUT / "final_camera_trajectories.json"

CONTEXT_PATH = OUTPUT / "context_preservation_test.json"

BLUR_PATH = OUTPUT / "background_blur_test.json"

EFFECT_PATH = OUTPUT / "segmentation_effects_test.json"

REPORT_PATH = OUTPUT / "context_aware_layout_test.json"

WEIGHTS = {
    "context_retention": 0.35,
    "subject_prominence": 0.30,
    "layout_stability": 0.20,
    "effect_support": 0.15
}

EFFECTS = ("none", "blur", "remove")

EPSILON = 1e-8


# ==========================================
# 2. GENERAL UTILITIES
# ==========================================

def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def experiment_key(result):

    return (
        result["scene_id"],
        result["aspect_ratio"],
        result["planning_mode"],
        tuple(result["selected_objects"])
    )


def group_key(result):

    return (
        result["scene_id"],
        result["aspect_ratio"],
        tuple(result["selected_objects"])
    )


def index_results(results, include_effect=False):

    indexed = {}

    for result in results:

        key = experiment_key(result)

        if include_effect:

            key += (result["requested_effect"],)

        if key in indexed:

            raise ValueError(
                f"Duplicate experiment: {key}"
            )

        if not result["passed"]:

            raise ValueError(
                f"Failed upstream experiment: {key}"
            )

        indexed[key] = result

    return indexed


def bbox_area(bbox):

    return (
        (bbox[2] - bbox[0])
        * (bbox[3] - bbox[1])
    )


def layout_signature(frame):

    return (
        frame["layout"],
        frame.get("arrangement")
    )


def count_switches(frames):

    switches = 0

    for previous, current in zip(
        frames, frames[1:]
    ):

        if (
            current["frame_id"]
            != previous["frame_id"] + 1
        ):
            continue

        if (
            layout_signature(previous)
            != layout_signature(current)
        ):

            switches += 1

    return switches


# ==========================================
# 3. WEIGHTED UTILITY SCORING
# ==========================================

def calculate_layout_score(features):

    available = {}

    for name, weight in WEIGHTS.items():

        value = features.get(name)

        if value is None:
            continue

        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):

            raise ValueError(
                f"Invalid feature: {name}"
            )

        available[name] = value

    total_weight = sum(
        WEIGHTS[name]
        for name in available
    )

    if total_weight <= 0:

        return None

    effective_weights = {
        name: WEIGHTS[name] / total_weight

        for name in available
    }

    contributions = {
        name: available[name]
        * effective_weights[name]

        for name in available
    }

    return {
        "features": available,

        "effective_weights":
            effective_weights,

        "contributions":
            contributions,

        "layout_score":
            sum(contributions.values())
    }


# ==========================================
# 4. HARD GEOMETRY CONSTRAINTS
# ==========================================

def validate_frame_geometry(
    frame,
    width,
    height
):

    if frame["layout"] == "none":

        return {
            "valid": not frame["viewports"],
            "geometry_available": False
        }

    selected = frame["selected_objects"]

    viewports = frame["viewports"]

    if (
        not selected
        or len(selected) != len(set(selected))
        or not viewports
    ):

        return {
            "valid": False,
            "geometry_available": True
        }

    assigned = []

    for viewport in viewports:

        crop = viewport["crop_bbox"]

        if not valid_bbox(crop, width, height):

            return {
                "valid": False,
                "geometry_available": True
            }

        for object_id in viewport["object_ids"]:

            assigned.append(object_id)

            bbox = frame["subject_bboxes"].get(
                object_id
            )

            if not valid_bbox(
                bbox, width, height
            ):

                return {
                    "valid": False,
                    "geometry_available": True
                }

            containment = calculate_retention(
                bbox, [crop]
            )

            if containment < 1 - EPSILON:

                return {
                    "valid": False,
                    "geometry_available": True
                }

    return {
        "valid": (
            Counter(assigned)
            == Counter(selected)
        ),

        "geometry_available": True
    }


# ==========================================
# 5. SUBJECT PROMINENCE
# ==========================================

def calculate_frame_prominence(
    frame,
    output_width,
    output_height,
    blur_plan=None
):

    if frame["layout"] == "none":
        return None

    canvas_area = (
        output_width * output_height
    )

    values = []

    for viewport in frame["viewports"]:

        crop_area = bbox_area(
            viewport["crop_bbox"]
        )

        if frame["layout"] == "fit_with_blur":

            if blur_plan is None:

                raise ValueError(
                    "Missing foreground geometry."
                )

            viewport_area = (
                blur_plan["foreground_area_percent"]
                / 100
            )

        elif frame["layout"] == "split_screen":

            viewport_area = (
                bbox_area(viewport["panel_bbox"])
                / canvas_area
            )

        else:

            viewport_area = 1.0

        for object_id in viewport["object_ids"]:

            subject_area = bbox_area(
                frame["subject_bboxes"][object_id]
            )

            prominence = (
                subject_area
                / crop_area
                * viewport_area
            )

            values.append(
                min(1.0, max(0.0, prominence))
            )

    return mean(values) if values else None


# ==========================================
# 6. FULL-SOURCE FALLBACK CANDIDATE
# ==========================================

def build_full_source_candidate(trajectory):

    candidate = deepcopy(trajectory)

    width = candidate["source_width"]
    height = candidate["source_height"]

    candidate["planning_mode"] = "full_source"

    for frame in candidate["frames"]:

        if frame["layout"] == "none":
            continue

        selected = frame["selected_objects"]

        boxes = [
            frame["subject_bboxes"][object_id]

            for object_id in selected
        ]

        enclosing_bbox = [
            min(b[0] for b in boxes),
            min(b[1] for b in boxes),
            max(b[2] for b in boxes),
            max(b[3] for b in boxes)
        ]

        frame["layout"] = "fit_with_blur"

        frame["arrangement"] = None

        frame["viewports"] = [
            {
                "viewport_id": "main",

                "object_ids": list(selected),

                "crop_bbox": [
                    0, 0, width, height
                ],

                "required_bbox":
                    enclosing_bbox,

                "crop_width": width,

                "crop_height": height,

                "camera_origin": [0, 0],

                "camera_center": [
                    width / 2,
                    height / 2
                ],

                "origin_bounds": {
                    "min_x": 0,
                    "max_x": 0,
                    "min_y": 0,
                    "max_y": 0
                }
            }
        ]

    # This is a new geometry candidate.
    # Old motion metrics must not be reused.

    candidate.pop("motion_metrics", None)
    candidate.pop("validation", None)

    candidate["passed"] = all(
        validate_frame_geometry(
            frame, width, height
        )["valid"]

        for frame in candidate["frames"]
    )

    candidate["execution_verified"] = False

    return candidate


# ==========================================
# 7. EFFECT SUPPORT
# ==========================================

def calculate_effect_support(
    frames,
    effect_frames,
    requested_effect
):

    if requested_effect == "none":

        return None

    supported = 0
    eligible = 0

    for frame, effect in zip(
        frames, effect_frames
    ):

        if frame["frame_id"] != effect["frame_id"]:

            raise ValueError(
                "Effect frame identity mismatch."
            )

        if frame["layout"] == "none":
            continue

        eligible += 1

        evidence = effect["mask_evidence"]

        complete = evidence[
            "all_masks_available"
        ]

        if not complete:
            continue

        if (
            requested_effect == "remove"
            and frame["layout"] == "fit_with_blur"
        ):
            continue

        supported += 1

    return (
        supported / eligible

        if eligible

        else None
    )


# ==========================================
# 8. CANDIDATE EVALUATION
# ==========================================

class ContextAwareLayoutSelector:

    def __init__(self):

        self.context_engine = (
            ContextPreservationEngine()
        )


    def evaluate_candidate(
        self,
        trajectory,
        context_result,
        effect_result,
        requested_effect,
        preserve_context=False
    ):

        frames = trajectory["frames"]

        width = trajectory["source_width"]
        height = trajectory["source_height"]

        geometry_checks = [
            validate_frame_geometry(
                frame, width, height
            )

            for frame in frames
        ]

        geometry_valid = all(
            check["valid"]
            for check in geometry_checks
        )

        available_frames = [
            frame

            for frame, check in zip(
                frames, geometry_checks
            )

            if check["geometry_available"]
        ]

        eligible = (
            geometry_valid
            and bool(available_frames)
        )

        result = {
            "scene_id": trajectory["scene_id"],

            "aspect_ratio":
                trajectory["aspect_ratio"],

            "planning_mode":
                trajectory["planning_mode"],

            "selected_objects":
                trajectory["selected_objects"],

            "requested_effect":
                requested_effect,

            "preserve_context":
                preserve_context,

            "geometry_valid":
                geometry_valid,

            "eligible": eligible,

            "available_frames":
                len(available_frames),

            "total_frames":
                len(frames),

            "features": None,

            "score_details": None,

            "layout_score": None,

            "rejection_reason": None,

            "execution_verified": False
        }

        if not eligible:

            result["rejection_reason"] = (
                "invalid_or_missing_geometry"
            )

            return result

        blur_plan = build_blur_plan(
            width,
            height,
            trajectory["aspect_ratio"]
        )

        output_width, output_height = (
            blur_plan["output_resolution"]
        )

        prominence_values = [
            calculate_frame_prominence(
                frame,
                output_width,
                output_height,
                blur_plan
            )

            for frame in available_frames
        ]

        prominence = mean(
            prominence_values
        )

        # Evaluate adjacent visible frames only.
        transitions = [
            (a, b)

            for a, b in zip(
                frames, frames[1:]
            )

            if (
                a["layout"] != "none"
                and b["layout"] != "none"
                and b["frame_id"]
                == a["frame_id"] + 1
            )
        ]

        visible_switches = sum(
            layout_signature(a)
            != layout_signature(b)

            for a, b in transitions
        )

        stability = (
            1 - visible_switches / len(transitions)

            if transitions

            else None
        )

        context_retention = context_result[
            "weighted_context_retention"
        ]

        effect_support = calculate_effect_support(
            frames,
            effect_result["frames"],
            requested_effect
        )

        # Explicit full-context preservation
        # requires complete source visibility.

        full_source_preserved = all(
            any(
                viewport["crop_bbox"]
                == [0, 0, width, height]

                for viewport in frame["viewports"]
            )

            for frame in available_frames
        )

        if (
            preserve_context
            and not full_source_preserved
        ):

            result["eligible"] = False

            result["rejection_reason"] = (
                "full_context_requirement_not_met"
            )

            return result

        # Explicit effects must be supported on
        # every available frame, at metadata level.

        if (
            requested_effect != "none"
            and effect_support != 1.0
        ):

            result["eligible"] = False

            result["rejection_reason"] = (
                "incomplete_effect_support"
            )

            return result

        # Background removal conflicts with
        # strict full-context preservation.

        if (
            preserve_context
            and requested_effect == "remove"
        ):

            result["eligible"] = False

            result["rejection_reason"] = (
                "context_removal_conflict"
            )

            return result

        features = {
            "context_retention":
                context_retention,

            "subject_prominence":
                prominence,

            "layout_stability":
                stability,

            "effect_support":
                effect_support
        }

        score = calculate_layout_score(
            features
        )

        result.update({
            "features": features,

            "score_details": score,

            "layout_score":
                score["layout_score"],

            "full_source_preserved":
                full_source_preserved,

            "visible_layout_switches":
                visible_switches,

            "total_layout_switches":
                count_switches(frames),

            "geometry_coverage_percent": (
                100 * len(available_frames)
                / len(frames)
            ),

            "effect_execution_verified": False
        })

        return result


    # ======================================
    # 9. DETERMINISTIC SELECTION
    # ======================================

    def select_layout(self, candidates):

        eligible = [
            candidate

            for candidate in candidates

            if candidate["eligible"]
        ]

        if not eligible:

            return {
                "selection_status":
                    "insufficient_evidence",

                "selected_strategy": None,

                "selected_score": None,

                "ranked_candidates": [],

                "rejected_candidates":
                    candidates,

                "execution_verified": False
            }

        ranked = sorted(
            eligible,

            key=lambda candidate: (
                -candidate["layout_score"],

                -candidate[
                    "geometry_coverage_percent"
                ],

                candidate[
                    "visible_layout_switches"
                ],

                candidate["planning_mode"]
            )
        )

        best = ranked[0]

        return {
            "selection_status": "selected",

            "selected_strategy":
                best["planning_mode"],

            "selected_score":
                best["layout_score"],

            "selected_candidate": best,

            "ranked_candidates": ranked,

            "rejected_candidates": [
                candidate

                for candidate in candidates

                if not candidate["eligible"]
            ],

            "execution_verified": False
        }


# ==========================================
# 10. OFFLINE TESTS
# ==========================================

def run_offline_tests():

    tests = {}

    full_features = {
        name: 1.0
        for name in WEIGHTS
    }

    tests["maximum_score"] = math.isclose(
        calculate_layout_score(
            full_features
        )["layout_score"],
        1.0
    )

    tests["minimum_score"] = (
        calculate_layout_score({
            name: 0.0
            for name in WEIGHTS
        })["layout_score"] == 0.0
    )

    tests["weighted_score"] = math.isclose(
        calculate_layout_score({
            "context_retention": 0.8,
            "subject_prominence": 0.6,
            "layout_stability": 0.9,
            "effect_support": 1.0
        })["layout_score"],
        0.79
    )

    tests["missing_feature_redistribution"] = (
        math.isclose(
            calculate_layout_score({
                "subject_prominence": 1.0
            })["layout_score"],
            1.0
        )
    )

    tests["missing_all_features"] = (
        calculate_layout_score({}) is None
    )

    for invalid in (
        -0.1, 1.1, float("nan"), True
    ):

        try:

            calculate_layout_score({
                "context_retention": invalid
            })

            passed = False

        except ValueError:

            passed = True

        tests[f"invalid_score_{invalid}"] = (
            passed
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

    tests["valid_subject_containment"] = (
        validate_frame_geometry(
            frame, 100, 100
        )["valid"]
    )

    invalid_frame = deepcopy(frame)

    invalid_frame["viewports"][0][
        "crop_bbox"
    ] = [0, 0, 30, 30]

    tests["partial_subject_rejected"] = (
        not validate_frame_geometry(
            invalid_frame, 100, 100
        )["valid"]
    )

    invalid_frame = deepcopy(frame)

    invalid_frame["viewports"][0][
        "object_ids"
    ] = ["A", "A"]

    tests["duplicate_assignment_rejected"] = (
        not validate_frame_geometry(
            invalid_frame, 100, 100
        )["valid"]
    )

    tests["subject_prominence"] = math.isclose(
        calculate_frame_prominence(
            frame, 100, 100
        ),
        0.16
    )

    tests["no_layout_switch"] = (
        count_switches([
            frame,
            {**frame, "frame_id": 1}
        ]) == 0
    )

    tests["layout_switch_detected"] = (
        count_switches([
            frame,

            {
                **frame,
                "frame_id": 1,
                "layout": "fit_with_blur"
            }
        ]) == 1
    )

    tests["frame_gap_not_counted"] = (
        count_switches([
            frame,

            {
                **frame,
                "frame_id": 3,
                "layout": "fit_with_blur"
            }
        ]) == 0
    )

    selector = ContextAwareLayoutSelector.__new__(
        ContextAwareLayoutSelector
    )

    tests["empty_candidates_abstention"] = (
        selector.select_layout([])[
            "selection_status"
        ] == "insufficient_evidence"
    )

    for name, passed in tests.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    return tests


# ==========================================
# 11. GROUP CONSISTENCY
# ==========================================

def verify_group_consistency(trajectories):

    reference = trajectories[0]

    reference_frames = reference["frames"]

    for candidate in trajectories[1:]:

        if (
            candidate["source_width"]
            != reference["source_width"]

            or candidate["source_height"]
            != reference["source_height"]

            or candidate["fps"]
            != reference["fps"]
        ):

            raise ValueError(
                "Candidate source mismatch."
            )

        if len(candidate["frames"]) != len(
            reference_frames
        ):

            raise ValueError(
                "Candidate frame count mismatch."
            )

        for a, b in zip(
            reference_frames,
            candidate["frames"]
        ):

            if (
                a["frame_id"] != b["frame_id"]

                or a["subject_bboxes"]
                != b["subject_bboxes"]

                or a["selected_objects"]
                != b["selected_objects"]

                or (a["layout"] == "none")
                != (b["layout"] == "none")
            ):

                raise ValueError(
                    "Incomparable candidate evidence."
                )


# ==========================================
# 12. MAIN BENCHMARK
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 65)
    print("CONTEXT-AWARE LAYOUT SELECTION")
    print("=" * 65)

    tests = run_offline_tests()

    if not all(tests.values()):

        raise RuntimeError(
            "Offline tests failed."
        )

    source = load_json(TRAJECTORY_PATH)

    context = load_json(CONTEXT_PATH)

    blur = load_json(BLUR_PATH)

    effects = load_json(EFFECT_PATH)

    expected_phases = [
        (source, "9.7.6.4"),
        (context, "9.7.7.1"),
        (blur, "9.7.7.2"),
        (effects, "9.7.7.3")
    ]

    for report, phase in expected_phases:

        if report["phase"] != phase:

            raise ValueError(
                f"Expected phase {phase}."
            )

    trajectories = index_results(
        source["trajectories"]
    )

    contexts = index_results(
        context["context_results"]
    )

    blur_results = index_results(
        blur["blur_results"]
    )

    effect_results = index_results(
        effects["segmentation_effect_results"],
        include_effect=True
    )

    if not trajectories:

        raise ValueError(
            "No source trajectories."
        )

    if not (
        trajectories.keys()
        == contexts.keys()
        == blur_results.keys()
    ):

        raise ValueError(
            "Upstream experiment mismatch."
        )

    expected_effect_keys = {
        key + (effect,)

        for key in trajectories

        for effect in EFFECTS
    }

    if effect_results.keys() != expected_effect_keys:

        raise ValueError(
            "Effect experiment mismatch."
        )

    groups = defaultdict(list)

    for trajectory in trajectories.values():

        groups[group_key(trajectory)].append(
            trajectory
        )

    selector = ContextAwareLayoutSelector()

    decisions = []

    scenarios = [
        ("balanced", "none", False),

        ("preserve_context", "none", True),

        ("selective_blur", "blur", False),

        ("background_removal", "remove", False)
    ]

    total_candidates = 0

    for key, candidates in groups.items():

        verify_group_consistency(
            candidates
        )

        reference = candidates[0]

        full_source = (
            build_full_source_candidate(
                reference
            )
        )

        if not full_source["passed"]:

            raise ValueError(
                "Full-source geometry invalid."
            )

        full_source_context = (
            selector.context_engine
            .analyze_trajectory(full_source)
        )

        if not full_source_context["passed"]:

            raise ValueError(
                "Full-source context validation failed."
            )

        for scenario, effect, preserve in scenarios:

            evaluations = []

            for candidate in (
                candidates + [full_source]
            ):

                is_full_source = (
                    candidate["planning_mode"]
                    == "full_source"
                )

                source_key = experiment_key(
                    reference
                    if is_full_source
                    else candidate
                )

                context_result = (
                    full_source_context

                    if is_full_source

                    else contexts[source_key]
                )

                effect_result = effect_results[
                    source_key + (effect,)
                ]

                evaluation = (
                    selector.evaluate_candidate(
                        candidate,
                        context_result,
                        effect_result,
                        effect,
                        preserve
                    )
                )

                evaluations.append(evaluation)

            total_candidates += len(
                evaluations
            )

            decision = selector.select_layout(
                evaluations
            )

            decision.update({
                "scene_id": key[0],

                "aspect_ratio": key[1],

                "selected_objects":
                    list(key[2]),

                "scenario": scenario,

                "requested_effect": effect,

                "preserve_context": preserve,

                "candidate_count":
                    len(evaluations)
            })

            decisions.append(decision)

            print(
                f"Scene {key[0]} | "
                f"{key[1]} | "
                f"{scenario} | "
                f"{decision['selected_strategy']} | "
                f"{decision['selection_status']}"
            )

    # ======================================
    # 13. FINAL VALIDATION
    # ======================================

    checks = []

    for decision in decisions:

        ranked = decision["ranked_candidates"]

        if decision["selection_status"] == "selected":

            best = ranked[0]

            checks.extend([
                best["eligible"],

                best["geometry_valid"],

                best["layout_score"]
                == decision["selected_score"],

                all(
                    best["layout_score"]
                    >= candidate["layout_score"]

                    for candidate in ranked
                ),

                (
                    not decision["preserve_context"]

                    or best["full_source_preserved"]
                ),

                (
                    decision["requested_effect"]
                    == "none"

                    or best["features"][
                        "effect_support"
                    ] == 1.0
                )
            ])

        else:

            checks.append(
                not ranked
                and decision["selected_strategy"]
                is None
            )

    passed = all(checks)

    scenario_summaries = {}

    for scenario, _, _ in scenarios:

        subset = [
            decision

            for decision in decisions

            if decision["scenario"] == scenario
        ]

        selected = [
            decision

            for decision in subset

            if decision["selection_status"]
            == "selected"
        ]

        scenario_summaries[scenario] = {
            "experiments": len(subset),

            "successful_selections":
                len(selected),

            "abstentions":
                len(subset) - len(selected),

            "strategy_distribution": dict(
                Counter(
                    decision["selected_strategy"]

                    for decision in selected
                )
            ),

            "mean_selected_score": (
                mean(
                    decision["selected_score"]

                    for decision in selected
                )

                if selected

                else None
            )
        }

    summary = {
        "offline_tests": len(tests),

        "passed_offline_tests":
            sum(tests.values()),

        "source_trajectories":
            len(trajectories),

        "comparison_groups":
            len(groups),

        "scenario_count":
            len(scenarios),

        "selection_experiments":
            len(decisions),

        "candidate_evaluations":
            total_candidates,

        "successful_selections": sum(
            decision["selection_status"]
            == "selected"

            for decision in decisions
        ),

        "abstentions": sum(
            decision["selection_status"]
            != "selected"

            for decision in decisions
        ),

        "validation_checks": len(checks),

        "passed_validation_checks":
            sum(checks),

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "rendering_verified": False,

        "context_aware_selection_passed":
            passed,

        "total_benchmark_seconds":
            time.perf_counter() - start
    }

    report = {
        "schema_version": "1.0",

        "phase": "9.7.7.4",

        "configuration": {
            "weights": WEIGHTS,

            "scenarios": scenarios
        },

        "summary": summary,

        "offline_tests": tests,

        "scenario_summaries":
            scenario_summaries,

        "layout_decisions": decisions,

        "limitations": [
            "Utility weights are heuristic.",

            "Only comparable existing trajectories "
            "and a full-source fallback are evaluated.",

            "Subject prominence uses bounding-box area.",

            "Layout stability measures visible layout "
            "switching, not camera acceleration.",

            "Missing context evidence is not scored.",

            "Effect support is metadata-level only.",

            "Strict effect requests abstain when "
            "complete mask evidence is unavailable.",

            "Full-source fallback motion is not "
            "rebenchmarked in this module.",

            "No video rendering is verified."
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
    print("LAYOUT SELECTION SUMMARY")
    print("=" * 65)

    print(json.dumps(summary, indent=4))

    print("\nSCENARIO COMPARISON")

    print(
        json.dumps(
            scenario_summaries,
            indent=4
        )
    )

    print(f"\nReport saved: {REPORT_PATH}")

    if not passed:

        raise SystemExit(1)

    return report


if __name__ == "__main__":

    main()