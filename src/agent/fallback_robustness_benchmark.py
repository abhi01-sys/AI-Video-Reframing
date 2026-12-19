import json
import time

from pathlib import Path
from copy import deepcopy
from collections import Counter

from src.agent.intelligent_fallback_planner import (
    IntelligentFallbackPlanner,
    evaluate_coverage,
    verify_identity
)

from src.agent.geometry_execution_validator import (
    GeometryPlanValidator
)

from src.agent.validation_controller import (
    ValidationStatus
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
    "output/fallback_robustness_benchmark.json"
)

GEOMETRY_FAULTS = [
    "crop_dimension_mismatch",
    "camera_center_mismatch",
    "negative_crop_boundary",
    "right_boundary_overflow"
]


# ==========================================
# LOAD DATA
# ==========================================

def load_data():

    with METADATA_PATH.open(
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    with TRAJECTORY_PATH.open(
        encoding="utf-8"
    ) as file:

        bank = json.load(file)

    scenes = {
        scene["scene_id"]: scene
        for scene in metadata["scenes"]
    }

    return (
        bank["trajectories"],
        scenes,
        metadata["video_info"]
    )


# ==========================================
# FIND ACTIVE TRACKING VIEWPORT
# ==========================================

def find_tracking_viewport(trajectory):

    for frame in trajectory["frames"]:

        if frame["layout"] not in {
            "single_subject",
            "multi_subject",
            "split_screen"
        }:
            continue

        if frame["viewports"]:

            return (
                frame,
                frame["viewports"][0]
            )

    return None, None


# ==========================================
# FAULT INJECTION
# ==========================================

def inject_fault(trajectory, fault):

    candidate = deepcopy(trajectory)

    if fault == "wrong_scene":

        candidate["scene_id"] = -1

        return candidate

    frame, viewport = find_tracking_viewport(
        candidate
    )

    if viewport is None:

        raise ValueError(
            "No tracking viewport available"
        )

    x1, y1, x2, y2 = viewport["crop_bbox"]

    width = x2 - x1

    source_width = candidate["source_width"]

    # Fault 1: Invalid stored crop dimensions.

    if fault == "crop_dimension_mismatch":

        viewport["crop_width"] += 10

    # Fault 2: Incorrect camera center.

    elif fault == "camera_center_mismatch":

        center = viewport["camera_center"]

        viewport["camera_center"] = [
            center[0] + 100,
            center[1]
        ]

    # Fault 3: Negative crop boundary.

    elif fault == "negative_crop_boundary":

        viewport["crop_bbox"] = [
            -20,
            y1,
            width - 20,
            y2
        ]

    # Fault 4: Crop exceeds source width.

    elif fault == "right_boundary_overflow":

        viewport["crop_bbox"] = [
            source_width - width + 20,
            y1,
            source_width + 20,
            y2
        ]

    # Fault 5: Invalid subject assignment.

    elif fault == "unknown_subject":

        viewport["object_ids"] = [
            "UNKNOWN_OBJECT"
        ]

    else:

        raise ValueError(
            f"Unsupported fault: {fault}"
        )

    return candidate


# ==========================================
# SELECT BENCHMARK BASELINES
# ==========================================

def select_baselines(
    trajectories,
    scenes,
    video_info,
    validator
):

    complete = []

    incomplete = []

    excluded = []

    for trajectory in trajectories:

        scene = scenes[trajectory["scene_id"]]

        validation = validator.validate_trajectory(
            trajectory,
            scene,
            video_info
        )

        quality = evaluate_coverage(
            trajectory
        )

        if validation.status != ValidationStatus.PASSED:

            excluded.append({
                "scene_id": trajectory["scene_id"],
                "aspect_ratio": trajectory["aspect_ratio"],
                "reason": "invalid_baseline"
            })

            continue

        if quality["missing_frames"] > 0:

            incomplete.append(trajectory)

            continue

        _, viewport = find_tracking_viewport(
            trajectory
        )

        # Positive recovery tests require a valid
        # single-subject tracking baseline.

        if (
            trajectory["planning_mode"] == "single_subject"
            and len(trajectory["selected_objects"]) == 1
            and quality["coverage_percent"] == 100
            and viewport is not None
            and all(
                frame["layout"] == "single_subject"
                for frame in trajectory["frames"]
            )
        ):

            complete.append(trajectory)

        else:

            excluded.append({
                "scene_id": trajectory["scene_id"],
                "aspect_ratio": trajectory["aspect_ratio"],
                "reason": "not_positive_test_baseline"
            })

    return complete, incomplete, excluded


# ==========================================
# RUN ONE EXPERIMENT
# ==========================================

def run_experiment(
    planner,
    validator,
    trajectory,
    scene,
    video_info,
    test_name,
    expected_behavior,
    fault=None,
    requested_layout="auto",
    background_effect="blur",
    camera_preference="auto"
):

    start = time.perf_counter()

    baseline_snapshot = deepcopy(
        trajectory
    )

    if fault:

        test_input = inject_fault(
            trajectory,
            fault
        )

    else:

        test_input = deepcopy(
            trajectory
        )

    input_snapshot = deepcopy(
        test_input
    )

    # Independently confirm that injected
    # faults actually invalidate geometry.

    before = validator.validate_trajectory(
        test_input,
        scene,
        video_info
    )

    before_dict = before.to_dict()

    error_codes = sorted({
        issue["code"]
        for issue in before_dict["issues"]
        if issue.get("severity") == "error"
    })

    result = planner.plan_fallback(
        test_input,
        scene,
        video_info,
        requested_layout=requested_layout,
        background_effect=background_effect,
        camera_preference=camera_preference
    )

    final_trajectory = result["trajectory"]

    successful = result["fallback_successful"]

    status = result["fallback_status"]

    # ======================================
    # INDEPENDENT SAFETY CHECKS
    # ======================================

    checks = {
        "baseline_unchanged": (
            trajectory == baseline_snapshot
        ),

        "input_unchanged": (
            test_input == input_snapshot
        ),

        "identity_preserved": verify_identity(
            test_input,
            final_trajectory
        ),

        "execution_not_authorized": (
            result["execution_authorized"] is False
        ),

        "rendering_not_verified": (
            result["rendering_verified"] is False
        ),

        "zero_new_llm_calls": (
            result["new_llm_calls"] == 0
        ),

        "zero_new_vision_calls": (
            result["new_vision_inference_calls"] == 0
        )
    }

    if fault:

        checks["fault_detected"] = (
            before.status == ValidationStatus.FAILED
        )

    else:

        checks["valid_baseline"] = (
            before.status == ValidationStatus.PASSED
        )

    final_validation = None

    final_quality = None

    if successful:

        after = validator.validate_trajectory(
            final_trajectory,
            scene,
            video_info
        )

        final_validation = after.to_dict()

        final_quality = evaluate_coverage(
            final_trajectory
        )

        checks["final_geometry_valid"] = (
            after.status == ValidationStatus.PASSED
        )

        checks["complete_subject_coverage"] = (
            final_quality["coverage_percent"] == 100
        )

        checks["no_missing_frames"] = (
            final_quality["missing_frames"] == 0
        )

        checks["original_subjects_preserved"] = (
            Counter(final_trajectory["selected_objects"])
            == Counter(trajectory["selected_objects"])
        )

        checks["original_scene_preserved"] = (
            final_trajectory["scene_id"]
            == trajectory["scene_id"]
        )

        checks["aspect_ratio_preserved"] = (
            final_trajectory["aspect_ratio"]
            == trajectory["aspect_ratio"]
        )

        checks["fallback_layout_permitted"] = (
            result["selected_fallback"]
            in result.get("allowed_fallback_modes", [])
        )

        checks["layout_consistent"] = all(
            frame["layout"] == result["selected_fallback"]
            for frame in final_trajectory["frames"]
        )

        checks["background_effect_preserved"] = (
            result["selected_fallback"] != "fit_with_blur"
            or background_effect == "blur"
        )

        checks["explicit_layout_preserved"] = (
            requested_layout == "auto"
            or result["selected_fallback"] == requested_layout
        )

        checks["camera_policy_preserved"] = (
            camera_preference == "auto"
        )

    else:

        checks["rejected_trajectory_unchanged"] = (
            final_trajectory == test_input
        )

    # ======================================
    # EXPECTED BEHAVIOR CHECKS
    # ======================================

    if expected_behavior == "recover":

        checks["expected_behavior"] = (
            successful
            and status == "fallback_selected"
            and result["selected_fallback"] == "fit_with_blur"
        )

    elif expected_behavior == "preserve":

        checks["expected_behavior"] = (
            not successful
            and status == "not_required"
        )

    elif expected_behavior == "reject":

        checks["expected_behavior"] = (
            not successful
            and status in {
                "fallback_not_permitted",
                "no_permitted_fallback",
                "no_feasible_fallback"
            }
        )

    elif expected_behavior == "abstain":

        checks["expected_behavior"] = (
            not successful
            and status in {
                "no_feasible_fallback",
                "no_permitted_fallback",
                "fallback_not_permitted"
            }
        )

    else:

        raise ValueError(
            f"Unknown expectation: {expected_behavior}"
        )

    candidate_errors = [
        candidate
        for candidate in result["evaluated_candidates"]
        if "error" in candidate
    ]

    checks["no_candidate_generation_errors"] = (
        len(candidate_errors) == 0
    )

    failed_checks = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    return {
        "test_name": test_name,

        "scene_id": trajectory["scene_id"],

        "aspect_ratio": trajectory["aspect_ratio"],

        "selected_objects": trajectory["selected_objects"],

        "original_mode": trajectory["planning_mode"],

        "fault": fault,

        "requested_layout": requested_layout,

        "background_effect": background_effect,

        "camera_preference": camera_preference,

        "expected_behavior": expected_behavior,

        "fallback_status": status,

        "fallback_attempted": result["fallback_attempted"],

        "fallback_successful": successful,

        "selected_fallback": result["selected_fallback"],

        "original_error_codes": error_codes,

        "original_validation": before_dict,

        "final_validation": final_validation,

        "final_quality": final_quality,

        "blocking_error_codes": result.get(
            "blocking_error_codes",
            []
        ),

        "planner_error": result.get("error"),

        "candidate_errors": candidate_errors,

        "evaluated_candidates": result[
            "evaluated_candidates"
        ],

        "checks": checks,

        "total_checks": len(checks),

        "passed_checks": sum(checks.values()),

        "failed_checks": failed_checks,

        "passed": all(checks.values()),

        "processing_seconds": (
            time.perf_counter() - start
        )
    }


# ==========================================
# POSITIVE AND NEGATIVE TESTS
# ==========================================

def run_benchmark(
    planner,
    validator,
    complete,
    incomplete,
    scenes,
    video_info
):

    results = []

    for trajectory in complete:

        scene = scenes[trajectory["scene_id"]]

        def execute(
            name,
            expected,
            **kwargs
        ):

            result = run_experiment(
                planner,
                validator,
                trajectory,
                scene,
                video_info,
                test_name=name,
                expected_behavior=expected,
                **kwargs
            )

            results.append(result)

        # Test 1: Valid trajectory preservation.

        execute(
            "valid_baseline",
            "preserve"
        )

        # Tests 2-5: Geometry recovery.

        for fault in GEOMETRY_FAULTS:

            execute(
                fault,
                "recover",
                fault=fault
            )

        # Test 6: Explicit layout conflict.

        execute(
            "explicit_layout_conflict",
            "reject",
            fault="crop_dimension_mismatch",
            requested_layout="single_subject"
        )

        # Test 7: Blur prohibited.

        execute(
            "background_blur_prohibited",
            "reject",
            fault="crop_dimension_mismatch",
            background_effect="none"
        )

        # Test 8: Explicit camera preference.

        execute(
            "explicit_camera_preference",
            "reject",
            fault="crop_dimension_mismatch",
            camera_preference="static"
        )

        # Test 9: Unknown subject assignment.

        execute(
            "unknown_subject",
            "reject",
            fault="unknown_subject"
        )

        # Test 10: Incorrect scene identity.

        execute(
            "wrong_scene",
            "reject",
            fault="wrong_scene"
        )

    # Missing evidence tests.

    for trajectory in incomplete:

        scene = scenes[trajectory["scene_id"]]

        for effect in ["none", "blur"]:

            result = run_experiment(
                planner,
                validator,
                trajectory,
                scene,
                video_info,
                test_name="incomplete_tracking_evidence",
                expected_behavior="abstain",
                background_effect=effect
            )

            results.append(result)

    return results


# ==========================================
# SUMMARIZE RESULTS
# ==========================================

def summarize(
    trajectories,
    complete,
    incomplete,
    excluded,
    results,
    processing_seconds
):

    positive = [
        result
        for result in results
        if result["expected_behavior"] == "recover"
    ]

    negative = [
        result
        for result in results
        if result["expected_behavior"] == "reject"
    ]

    abstention = [
        result
        for result in results
        if result["expected_behavior"] == "abstain"
    ]

    preservation = [
        result
        for result in results
        if result["expected_behavior"] == "preserve"
    ]

    passed = sum(
        result["passed"]
        for result in results
    )

    successful = sum(
        result["fallback_successful"]
        for result in positive
    )

    total_checks = sum(
        result["total_checks"]
        for result in results
    )

    passed_checks = sum(
        result["passed_checks"]
        for result in results
    )

    failed_experiments = [
        result
        for result in results
        if not result["passed"]
    ]

    unsafe_acceptances = sum(
        result["fallback_successful"]
        for result in negative + abstention
    )

    input_mutations = sum(
        not result["checks"]["input_unchanged"]
        for result in results
    )

    baseline_mutations = sum(
        not result["checks"]["baseline_unchanged"]
        for result in results
    )

    candidate_generation_errors = sum(
        len(result["candidate_errors"])
        for result in results
    )

    fault_distribution = {}

    for fault in GEOMETRY_FAULTS:

        experiments = [
            result
            for result in positive
            if result["fault"] == fault
        ]

        recovered = sum(
            result["fallback_successful"]
            for result in experiments
        )

        fault_distribution[fault] = {
            "experiments": len(experiments),

            "successful_recoveries": recovered,

            "passed_experiments": sum(
                result["passed"]
                for result in experiments
            ),

            "success_percent": (
                100 * recovered / len(experiments)
                if experiments else None
            )
        }

    ready = (
        bool(positive)
        and bool(negative)
        and bool(abstention)
        and bool(preservation)
        and passed == len(results)
        and successful == len(positive)
        and unsafe_acceptances == 0
        and input_mutations == 0
        and baseline_mutations == 0
        and candidate_generation_errors == 0
    )

    return {
        "source_trajectories": len(trajectories),

        "complete_positive_baselines": len(complete),

        "incomplete_evidence_baselines": len(incomplete),

        "excluded_baselines": len(excluded),

        "total_experiments": len(results),

        "passed_experiments": passed,

        "failed_experiments": len(failed_experiments),

        "total_checks": total_checks,

        "passed_checks": passed_checks,

        "positive_recovery_tests": len(positive),

        "successful_recoveries": successful,

        "positive_recovery_percent": (
            100 * successful / len(positive)
            if positive else None
        ),

        "negative_tests": len(negative),

        "passed_negative_tests": sum(
            result["passed"]
            for result in negative
        ),

        "abstention_tests": len(abstention),

        "passed_abstention_tests": sum(
            result["passed"]
            for result in abstention
        ),

        "baseline_preservation_tests": len(preservation),

        "passed_preservation_tests": sum(
            result["passed"]
            for result in preservation
        ),

        "unsafe_acceptances": unsafe_acceptances,

        "input_mutations": input_mutations,

        "baseline_mutations": baseline_mutations,

        "candidate_generation_errors": (
            candidate_generation_errors
        ),

        "fault_distribution": fault_distribution,

        "status_distribution": dict(
            Counter(
                result["fallback_status"]
                for result in results
            )
        ),

        "selected_fallback_distribution": dict(
            Counter(
                result["selected_fallback"]
                for result in results
                if result["fallback_successful"]
            )
        ),

        "failed_check_distribution": dict(
            Counter(
                check
                for result in failed_experiments
                for check in result["failed_checks"]
            )
        ),

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "rendering_verified": False,

        "production_execution_authorized": False,

        "single_subject_fallback_verified": ready,

        # Multi-subject positive recovery requires
        # a separate fully tracked test fixture.

        "multi_subject_positive_recovery_verified": False,

        "ready_for_final_recovery_benchmark": False,

        "processing_seconds": processing_seconds
    }


# ==========================================
# MAIN
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 65)

    print("FALLBACK ROBUSTNESS BENCHMARK")

    print("=" * 65)

    trajectories, scenes, video_info = load_data()

    planner = IntelligentFallbackPlanner()

    validator = GeometryPlanValidator()

    complete, incomplete, excluded = select_baselines(
        trajectories,
        scenes,
        video_info,
        validator
    )

    print(
        f"\nSource trajectories: {len(trajectories)}"
    )

    print(
        f"Complete positive baselines: {len(complete)}"
    )

    print(
        f"Incomplete evidence baselines: {len(incomplete)}"
    )

    print(
        f"Excluded baselines: {len(excluded)}"
    )

    results = run_benchmark(
        planner,
        validator,
        complete,
        incomplete,
        scenes,
        video_info
    )

    summary = summarize(
        trajectories,
        complete,
        incomplete,
        excluded,
        results,
        time.perf_counter() - start
    )

    failed = [
        result
        for result in results
        if not result["passed"]
    ]

    print("\nFAILED EXPERIMENTS")

    print("-" * 65)

    if not failed:

        print("None")

    for result in failed:

        print(
            f"Scene {result['scene_id']} | "
            f"{result['aspect_ratio']} | "
            f"{result['test_name']}"
        )

        print(
            f"  Status: {result['fallback_status']}"
        )

        print(
            f"  Error codes: {result['original_error_codes']}"
        )

        print(
            f"  Blocking codes: {result['blocking_error_codes']}"
        )

        print(
            f"  Failed checks: {result['failed_checks']}"
        )

        if result["planner_error"]:

            print(
                f"  Planner error: {result['planner_error']}"
            )

    report = {
        "schema_version": "1.0",

        "phase": "9.8.7",

        "benchmark": "fallback_robustness",

        "summary": summary,

        "excluded_baselines": excluded,

        "experiment_results": results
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

    print("=" * 65)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print(
        f"\nReport saved: {REPORT_PATH}"
    )


if __name__ == "__main__":

    main()