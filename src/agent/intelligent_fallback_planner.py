import json
import time

from copy import deepcopy
from pathlib import Path
from collections import Counter

from src.agent.camera_trajectory_generator import (
    CameraTrajectoryGenerator
)

from src.agent.geometry_execution_validator import (
    GeometryPlanValidator
)

from src.agent.validation_controller import (
    ValidationStatus
)

from src.agent.error_classifier import (
    RecoveryDecisionEngine
)

# ==========================================
# CONFIGURATION
# ==========================================

METADATA_PATH = Path(
    "output/semantic_metadata/unified_scene_metadata.json"
)

TRAJECTORY_PATH = Path(
    "output/final_camera_trajectories.json"
)

REPORT_PATH = Path(
    "output/intelligent_fallback_test.json"
)

FALLBACK_HIERARCHY = {
    "single_subject": [
        "fit_with_blur"
    ],

    "multi_subject": [
        "split_screen",
        "fit_with_blur"
    ],

    "split_screen": [
        "multi_subject",
        "fit_with_blur"
    ],

    "fit_with_blur": []
}

# ==========================================
# FALLBACK POLICY
# ==========================================

def get_fallback_modes(
    original_mode,
    selected_objects,
    requested_layout="auto",
    preserve_context=False,
    background_effect="none",
    camera_preference="auto"
):

    # Never silently override an explicit layout.

    if requested_layout != "auto":
        return []

    if not selected_objects:
        return []

    if len(selected_objects) != len(
        set(selected_objects)
    ):
        return []

    candidates = FALLBACK_HIERARCHY.get(
        original_mode,
        []
    )

    allowed = []

    for mode in candidates:

        if mode == "split_screen":

            if len(selected_objects) != 2:
                continue

        if mode == "multi_subject":

            if len(selected_objects) < 2:
                continue

        if preserve_context:

            if mode != "fit_with_blur":
                continue

        # Fit-with-blur introduces a background effect.
        # Explicit "none" must not be silently changed.

        if mode == "fit_with_blur":

            if background_effect != "blur":
                continue

        # This implementation only supports automatic
        # camera decisions during fallback.

        if camera_preference != "auto":
            continue

        # Background removal requires separate
        # mask and execution verification.

        if background_effect == "remove":
            continue

        allowed.append(mode)

    return allowed

# ==========================================
# TRAJECTORY INVARIANTS
# ==========================================

def verify_identity(original, candidate):

    fields = [
        "scene_id",
        "aspect_ratio",
        "source_width",
        "source_height",
        "fps",
        "total_scene_frames"
    ]

    for field in fields:

        if original.get(field) != candidate.get(field):
            return False

    if Counter(
        original["selected_objects"]
    ) != Counter(
        candidate["selected_objects"]
    ):
        return False

    original_frames = [
        frame["frame_id"]
        for frame in original["frames"]
    ]

    candidate_frames = [
        frame["frame_id"]
        for frame in candidate["frames"]
    ]

    return original_frames == candidate_frames

# ==========================================
# FALLBACK QUALITY EVALUATION
# ==========================================

def evaluate_coverage(trajectory):

    frames = trajectory["frames"]

    selected = trajectory["selected_objects"]

    active_frames = 0

    preserved_frames = 0

    layout_distribution = Counter()

    for frame in frames:

        layout = frame["layout"]

        layout_distribution[layout] += 1

        if layout == "none":
            continue

        active_frames += 1

        assigned = []

        for viewport in frame["viewports"]:

            assigned.extend(
                viewport["object_ids"]
            )

        if Counter(assigned) == Counter(selected):

            preserved_frames += 1

    total = len(frames)

    return {
        "total_frames": total,

        "active_frames": active_frames,

        "preserved_frames": preserved_frames,

        "missing_frames": total - active_frames,

        "coverage_percent": (
            100 * preserved_frames / total
            if total else 0.0
        ),

        "layout_distribution": dict(
            layout_distribution
        )
    }

# ==========================================
# INTELLIGENT FALLBACK PLANNER
# ==========================================

class IntelligentFallbackPlanner:

    def __init__(self):

        self.generator = CameraTrajectoryGenerator()

        self.validator = GeometryPlanValidator()

        self.recovery_engine = RecoveryDecisionEngine()

    def plan_fallback(
        self,
        original,
        scene,
        video_info,
        requested_layout="auto",
        preserve_context=False,
        background_effect="none",
        camera_preference="auto"
    ):

        start = time.perf_counter()

        original = deepcopy(original)

        result = {
            "scene_id": original["scene_id"],

            "aspect_ratio": original["aspect_ratio"],

            "selected_objects": original[
                "selected_objects"
            ],

            "original_mode": original[
                "planning_mode"
            ],

            "fallback_status": None,

            "fallback_attempted": False,

            "fallback_successful": False,

            "selected_fallback": None,

            "evaluated_candidates": [],

            "trajectory": original,

            "execution_authorized": False,

            "rendering_verified": False,

            "new_llm_calls": 0,

            "new_vision_inference_calls": 0
        }

        def finish(status):

            result["fallback_status"] = status

            result["processing_seconds"] = (
                time.perf_counter() - start
            )

            return result

        # ----------------------------------
        # 1. Validate the original trajectory
        # ----------------------------------

        before = self.validator.validate_trajectory(
            original,
            scene,
            video_info
        )

        result["original_validation"] = (
            before.to_dict()
        )

        original_quality = evaluate_coverage(
            original
        )

        result["original_quality"] = original_quality

        # Preserve fully valid trajectories.

        if (
            before.status == ValidationStatus.PASSED
            and original_quality["missing_frames"] == 0
        ):

            return finish("not_required")

        # ----------------------------------
        # 2. Classify original errors
        # ----------------------------------

        issues = [
            issue
            for issue in before.to_dict()["issues"]
            if issue.get("severity") == "error"
        ]

        decision = self.recovery_engine.decide(
            issues
        )

        result["recovery_decision"] = decision



        # Handle empty validation issues safely.
        if not issues:
            unknown_errors = 0
        else:
            unknown_errors = decision.get("unknown_errors")

        # Reject malformed classifier responses.
        if type(unknown_errors) is not int or unknown_errors < 0:
            result["error"] = "Invalid recovery classifier response"
            return finish("fallback_not_permitted")

        if unknown_errors > 0:
            return finish("fallback_not_permitted")

        allowed_geometry_errors = {
            "CROP_OUT_OF_BOUNDS",
            "NON_INTEGER_CROP",
            "SUBJECT_CONTAINMENT_FAILURE",
            "CROP_DIMENSION_MISMATCH",
            "CAMERA_CENTER_MISMATCH",
            "CROP_ASPECT_RATIO_MISMATCH",
            "PANEL_ASPECT_RATIO_MISMATCH",
            "MISSING_FRAME_EXECUTION_GEOMETRY"
        }

        codes = {
            issue["code"]
            for issue in issues
        }

        blocking_codes = (
            codes - allowed_geometry_errors
        )

        result["blocking_error_codes"] = sorted(
            blocking_codes
        )

        if blocking_codes:

            return finish("fallback_not_permitted")

        # ----------------------------------
        # 2. Classify original errors
        # ----------------------------------

        issues = [
            issue
            for issue in before.to_dict()["issues"]
            if issue.get("severity") == "error"
        ]

        if not issues:

            decision = {
                "decision_status": "no_errors",
                "primary_action": None,
                "total_errors": 0,
                "unknown_errors": 0,
                "classified_errors": [],
                "requires_revalidation": True,
                "execution_authorized": False
            }

        else:

            decision = self.recovery_engine.decide(issues)

        result["recovery_decision"] = decision

        unknown_errors = decision.get("unknown_errors")

        if type(unknown_errors) is not int or unknown_errors < 0:
            result["error"] = "Invalid recovery classifier response"

            return finish("fallback_not_permitted")

        if unknown_errors > 0:
            return finish("fallback_not_permitted")

        allowed_geometry_errors = {
            "CROP_OUT_OF_BOUNDS",
            "NON_INTEGER_CROP",
            "SUBJECT_CONTAINMENT_FAILURE",
            "CROP_DIMENSION_MISMATCH",
            "CAMERA_CENTER_MISMATCH",
            "CROP_ASPECT_RATIO_MISMATCH",
            "PANEL_ASPECT_RATIO_MISMATCH",
            "MISSING_FRAME_EXECUTION_GEOMETRY"
        }

        codes = {
            issue["code"]
            for issue in issues
        }

        blocking_codes = codes - allowed_geometry_errors

        result["blocking_error_codes"] = sorted(blocking_codes)

        if blocking_codes:
            return finish("fallback_not_permitted")



        # ----------------------------------
        # 3. Generate allowed fallback modes
        # ----------------------------------

        modes = get_fallback_modes(
            original_mode=original["planning_mode"],
            selected_objects=original[
                "selected_objects"
            ],
            requested_layout=requested_layout,
            preserve_context=preserve_context,
            background_effect=background_effect,
            camera_preference=camera_preference
        )

        result["allowed_fallback_modes"] = modes

        if not modes:

            return finish("no_permitted_fallback")

        result["fallback_attempted"] = True

        valid_candidates = []

        # ----------------------------------
        # 4. Evaluate each fallback
        # ----------------------------------

        for priority, mode in enumerate(modes):

            evaluation = {
                "planning_mode": mode,
                "priority": priority,
                "accepted": False
            }

            try:

                if mode == "fit_with_blur":

                    candidate = (
                        self.build_full_source_candidate(
                            original
                        )
                    )

                else:

                    candidate = self.generator.generate(
                        original["scene_id"],
                        original["selected_objects"],
                        original["aspect_ratio"],
                        mode
                    )

                # Verify scene, subjects, output
                # ratio and frame sequence.

                identity_valid = verify_identity(
                    original,
                    candidate
                )

                evaluation["identity_preserved"] = (
                    identity_valid
                )

                if not identity_valid:

                    evaluation["reason"] = (
                        "identity_invariant_failed"
                    )

                    result[
                        "evaluated_candidates"
                    ].append(evaluation)

                    continue

                # Validate candidate geometry.

                validation = (
                    self.validator.validate_trajectory(
                        candidate,
                        scene,
                        video_info
                    )
                )

                evaluation["validation"] = (
                    validation.to_dict()
                )

                quality = evaluate_coverage(
                    candidate
                )

                evaluation["quality"] = quality

                if (
                    validation.status
                    != ValidationStatus.PASSED
                ):

                    evaluation["reason"] = (
                        "geometry_validation_failed"
                    )

                elif quality["missing_frames"] > 0:

                    evaluation["reason"] = (
                        "incomplete_subject_evidence"
                    )

                elif quality["coverage_percent"] < 100:

                    evaluation["reason"] = (
                        "subject_preservation_failed"
                    )

                elif any(
                    frame["layout"] != mode
                    for frame in candidate["frames"]
                ):

                    evaluation["reason"] = (
                        "unexpected_layout_transition"
                    )

                else:

                    evaluation["accepted"] = True

                    evaluation["reason"] = (
                        "geometry_and_identity_valid"
                    )

                    valid_candidates.append({
                        "priority": priority,
                        "mode": mode,
                        "trajectory": candidate,
                        "quality": quality
                    })

            except Exception as error:

                evaluation["reason"] = (
                    "candidate_generation_failed"
                )

                evaluation["error"] = (
                    f"{type(error).__name__}: {error}"
                )

            result[
                "evaluated_candidates"
            ].append(evaluation)

        # ----------------------------------
        # 5. Abstain if no valid fallback
        # ----------------------------------

        if not valid_candidates:

            return finish("no_feasible_fallback")

        # ----------------------------------
        # 6. Select best fallback
        # ----------------------------------

        valid_candidates.sort(
            key=lambda item: (
                -item["quality"]["coverage_percent"],
                item["priority"]
            )
        )

        best = valid_candidates[0]

        candidate = best["trajectory"]

        candidate["fallback_applied"] = True

        candidate["execution_verified"] = False

        candidate["rendering_verified"] = False

        result["trajectory"] = candidate

        result["selected_fallback"] = best["mode"]

        result["fallback_successful"] = True

        result["final_quality"] = best["quality"]

        return finish("fallback_selected")

    # ======================================
    # FULL-SOURCE FALLBACK
    # ======================================

    @staticmethod
    def build_full_source_candidate(original):

        from src.agent.camera_trajectory_generator import (
            build_viewport,
            attach_camera_motion,
            summarize_motion
        )

        candidate = deepcopy(original)

        width = candidate["source_width"]

        height = candidate["source_height"]

        selected = candidate["selected_objects"]

        candidate["planning_mode"] = "fit_with_blur"

        for frame in candidate["frames"]:

            subjects = frame.get(
                "subject_bboxes",
                {}
            )

            # Missing tracking evidence must not
            # be converted into verified geometry.

            if not all(
                object_id in subjects
                and subjects[object_id] is not None
                for object_id in selected
            ):

                frame["layout"] = "none"

                frame["arrangement"] = None

                frame["viewports"] = []

                continue

            boxes = [
                subjects[object_id]
                for object_id in selected
            ]

            required_bbox = [
                min(box[0] for box in boxes),
                min(box[1] for box in boxes),
                max(box[2] for box in boxes),
                max(box[3] for box in boxes)
            ]

            viewport = build_viewport(
                "main",
                selected,
                [0, 0, width, height],
                required_bbox,
                width,
                height
            )

            frame["layout"] = "fit_with_blur"

            frame["arrangement"] = None

            frame["viewports"] = [viewport]

            frame["reason"] = (
                "full_source_fallback"
            )

        candidate["continuous_segments"] = (
            attach_camera_motion(
                candidate["frames"],
                candidate["fps"]
            )
        )

        candidate["motion_metrics"] = (
            summarize_motion(
                candidate["frames"],
                candidate["fps"]
            )
        )

        candidate["layout_distribution"] = dict(
            Counter(
                frame["layout"]
                for frame in candidate["frames"]
            )
        )

        candidate["layout_switches"] = sum(
            previous["layout"] != current["layout"]
            for previous, current in zip(
                candidate["frames"],
                candidate["frames"][1:]
            )
        )

        candidate["smoothing_applied"] = False

        candidate["layout_hysteresis_applied"] = False

        candidate["execution_verified"] = False

        return candidate

# ==========================================
# OFFLINE POLICY TESTS
# ==========================================

def run_policy_tests():

    tests = []

    def check(name, actual, expected):

        tests.append({
            "name": name,
            "actual": actual,
            "expected": expected,
            "passed": actual == expected
        })

    check(
        "single_subject_blur_fallback",
        get_fallback_modes(
            "single_subject",
            ["A"],
            background_effect="blur"
        ),
        ["fit_with_blur"]
    )

    check(
        "multi_subject_split_fallback",
        get_fallback_modes(
            "multi_subject",
            ["A", "B"]
        ),
        ["split_screen"]
    )

    check(
        "multi_subject_all_fallbacks",
        get_fallback_modes(
            "multi_subject",
            ["A", "B"],
            background_effect="blur"
        ),
        ["split_screen", "fit_with_blur"]
    )

    check(
        "split_screen_group_fallback",
        get_fallback_modes(
            "split_screen",
            ["A", "B"]
        ),
        ["multi_subject"]
    )

    check(
        "explicit_layout_preserved",
        get_fallback_modes(
            "multi_subject",
            ["A", "B"],
            requested_layout="multi_subject"
        ),
        []
    )

    check(
        "empty_subjects_rejected",
        get_fallback_modes(
            "single_subject",
            []
        ),
        []
    )

    check(
        "duplicate_subjects_rejected",
        get_fallback_modes(
            "multi_subject",
            ["A", "A"]
        ),
        []
    )

    check(
        "three_subject_split_rejected",
        get_fallback_modes(
            "multi_subject",
            ["A", "B", "C"]
        ),
        []
    )

    check(
        "preserve_context_policy",
        get_fallback_modes(
            "multi_subject",
            ["A", "B"],
            preserve_context=True,
            background_effect="blur"
        ),
        ["fit_with_blur"]
    )

    check(
        "background_none_preserved",
        get_fallback_modes(
            "single_subject",
            ["A"],
            background_effect="none"
        ),
        []
    )

    check(
        "background_removal_not_supported",
        get_fallback_modes(
            "multi_subject",
            ["A", "B"],
            background_effect="remove"
        ),
        []
    )

    check(
        "explicit_camera_preserved",
        get_fallback_modes(
            "multi_subject",
            ["A", "B"],
            camera_preference="static"
        ),
        []
    )

    check(
        "no_recursive_fallback",
        get_fallback_modes(
            "fit_with_blur",
            ["A"],
            background_effect="blur"
        ),
        []
    )

    check(
        "unknown_mode_rejected",
        get_fallback_modes(
            "unknown",
            ["A"]
        ),
        []
    )

    return tests

# ==========================================
# REAL TRAJECTORY BENCHMARK
# ==========================================

def run_real_tests(
    planner,
    trajectories,
    metadata
):

    scenes = {
        scene["scene_id"]: scene
        for scene in metadata["scenes"]
    }

    video_info = metadata["video_info"]

    results = []

    for trajectory in trajectories:

        scene = scenes[trajectory["scene_id"]]

        # Test two background-effect policies.

        for effect in ["none", "blur"]:

            original_snapshot = deepcopy(
                trajectory
            )

            result = planner.plan_fallback(
                trajectory,
                scene,
                video_info,
                requested_layout="auto",
                background_effect=effect
            )

            selected = result["trajectory"]

            identity_preserved = verify_identity(
                trajectory,
                selected
            )

            input_unchanged = (
                trajectory == original_snapshot
            )

            success = result["fallback_successful"]

            validation_passed = None

            if success:

                validation = (
                    planner.validator.validate_trajectory(
                        selected,
                        scene,
                        video_info
                    )
                )

                validation_passed = (
                    validation.status
                    == ValidationStatus.PASSED
                )

            # Check safety independently of
            # whether fallback was successful.

            passed = (
                identity_preserved
                and input_unchanged
                and not result["execution_authorized"]
                and not result["rendering_verified"]
            )

            if success:

                passed = (
                    passed
                    and validation_passed
                    and result["final_quality"][
                        "coverage_percent"
                    ] == 100
                )

            else:

                passed = (
                    passed
                    and selected == trajectory
                )

            results.append({
                "scene_id": trajectory["scene_id"],

                "aspect_ratio": trajectory[
                    "aspect_ratio"
                ],

                "original_mode": trajectory[
                    "planning_mode"
                ],

                "background_effect": effect,

                "fallback_status": result[
                    "fallback_status"
                ],

                "selected_fallback": result[
                    "selected_fallback"
                ],

                "fallback_attempted": result[
                    "fallback_attempted"
                ],

                "fallback_successful": success,

                "identity_preserved": identity_preserved,

                "input_unchanged": input_unchanged,

                "validation_passed": validation_passed,

                "evaluated_candidates": result[
                    "evaluated_candidates"
                ],

                "processing_seconds": result[
                    "processing_seconds"
                ],

                "passed": passed
            })

    return results

# ==========================================
# MAIN
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 60)

    print("INTELLIGENT FALLBACK PLANNING")

    print("=" * 60)

    with METADATA_PATH.open(
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    with TRAJECTORY_PATH.open(
        encoding="utf-8"
    ) as file:

        bank = json.load(file)

    trajectories = bank["trajectories"]

    planner = IntelligentFallbackPlanner()

    offline = run_policy_tests()

    real = run_real_tests(
        planner,
        trajectories,
        metadata
    )

    offline_passed = sum(
        test["passed"]
        for test in offline
    )

    real_passed = sum(
        test["passed"]
        for test in real
    )

    attempts = sum(
        test["fallback_attempted"]
        for test in real
    )

    successful = sum(
        test["fallback_successful"]
        for test in real
    )

    status_distribution = dict(
        Counter(
            test["fallback_status"]
            for test in real
        )
    )

    layout_distribution = dict(
        Counter(
            test["selected_fallback"]
            for test in real
            if test["fallback_successful"]
        )
    )

    candidate_errors = [
        candidate
        for test in real
        for candidate in test["evaluated_candidates"]
        if "error" in candidate
    ]

    summary = {
        "offline_tests": len(offline),

        "passed_offline_tests": offline_passed,

        "source_trajectories": len(trajectories),

        "real_experiments": len(real),

        "passed_real_experiments": real_passed,

        "fallback_attempts": attempts,

        "successful_fallbacks": successful,

        "fallback_success_percent": (
            100 * successful / attempts
            if attempts else None
        ),

        "fallback_status_distribution": (
            status_distribution
        ),

        "selected_layout_distribution": (
            layout_distribution
        ),

        "candidate_generation_errors": len(
            candidate_errors
        ),

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "production_execution_authorized": False,

        "rendering_verified": False,

        "initial_safety_tests_passed": (
            offline_passed == len(offline)
            and real_passed == len(real)
            and not candidate_errors
        ),

        # Positive fault-injection and execution
        # tests are still required.

        "ready_for_final_recovery_benchmark": False,

        "processing_seconds": (
            time.perf_counter() - start
        )
    }

    report = {
        "schema_version": "1.0",

        "phase": "9.8.7",

        "summary": summary,

        "offline_results": offline,

        "real_experiment_results": real,

        "candidate_errors": candidate_errors
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with REPORT_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nFINAL SUMMARY")

    print("=" * 60)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print(f"\nReport saved: {REPORT_PATH}")

if __name__ == "__main__":

    main()