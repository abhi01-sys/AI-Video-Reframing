import json
import time
import tempfile

from pathlib import Path
from copy import deepcopy
from collections import Counter

from src.agent.intelligent_fallback_planner import (
    IntelligentFallbackPlanner,
    evaluate_coverage,
    verify_identity
)

from src.agent.camera_trajectory_generator import (
    CameraTrajectoryGenerator,
    build_viewport,
    attach_camera_motion,
    summarize_motion
)

from src.agent.subject_geometry_analyzer import SubjectGeometryAnalyzer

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
    "output/multi_subject_fallback_benchmark.json"
)

WIDTH = 1920
HEIGHT = 1140
FPS = 30
TOTAL_FRAMES = 12

SUBJECTS = ["S1_ID1", "S1_ID2"]

RATIOS = [
    "9:16",
    "16:9",
    "1:1",
    "4:5"
]

GEOMETRY_FAULTS = [
    "crop_dimension_mismatch",
    "camera_center_mismatch",
    "negative_boundary",
    "right_boundary"
]


# ==========================================
# SYNTHETIC SUBJECT CONFIGURATIONS
# ==========================================

CONFIGURATIONS = {

    # Both subjects fit inside a common crop.
    "close_subjects": [
        [720, 300, 900, 800],
        [940, 300, 1120, 800]
    ],

    # Subjects are too far apart for
    # a common portrait crop.
    "separated_subjects": [
        [80, 300, 260, 800],
        [1660, 300, 1840, 800]
    ],

    # Subjects are individually too wide
    # for normal portrait split panels.
    "large_subjects": [
        [0, 100, 1500, 1050],
        [420, 100, 1920, 1050]
    ]
}


# ==========================================
# BUILD CONTROLLED METADATA
# ==========================================

def build_fixture(configuration, missing=False):

    boxes = CONFIGURATIONS[configuration]

    objects = []

    for index, object_id in enumerate(SUBJECTS):

        bbox = boxes[index]

        trajectory = []

        for frame_id in range(TOTAL_FRAMES):

            # Deliberately remove one observation.
            if (
                missing
                and index == 1
                and frame_id == 5
            ):
                continue

            x1, y1, x2, y2 = bbox

            trajectory.append({
                "frame_id": frame_id,
                "bbox": list(bbox),
                "center": [
                    (x1 + x2) / 2,
                    (y1 + y2) / 2
                ],
                "confidence": 0.99
            })

        objects.append({
            "object_id": object_id,
            "track_id": index + 1,
            "label": "person",
            "tracked_frames": len(trajectory),
            "retained_by_importance_filter": True,
            "visual_importance": 0.9,
            "visual_features": {},
            "semantic_observation_count": 0,
            "semantic_query_statistics": [],
            "best_matching_query": None,
            "trajectory": trajectory
        })

    scene = {
        "scene_id": 1,
        "start_frame": 0,
        "end_frame": TOTAL_FRAMES,
        "start_time": 0.0,
        "end_time": TOTAL_FRAMES / FPS,
        "duration": TOTAL_FRAMES / FPS,
        "total_frames": TOTAL_FRAMES,
        "primary_object": SUBJECTS[0],
        "persistent_objects": objects,
        "sampled_frames": [],
        "segmentation": {}
    }

    video_info = {
        "width": WIDTH,
        "height": HEIGHT,
        "fps": FPS,
        "total_frames": TOTAL_FRAMES,
        "duration": TOTAL_FRAMES / FPS
    }

    return {
        "schema_version": "1.0",
        "video_info": video_info,
        "semantic_queries": [],
        "scenes": [scene]
    }


# ==========================================
# BUILD TEST PLANNER
# ==========================================

def create_fixture_planner(metadata_path):

    planner = IntelligentFallbackPlanner()

    # Redirect only this planner's generator.
    # Production metadata is not modified.

    analyzer = SubjectGeometryAnalyzer(metadata_path=metadata_path)
    planner.generator.geometry_analyzer = analyzer
    planner.generator.fps = analyzer.video_info["fps"]

    return planner


# ==========================================
# ENCLOSING BOUNDING BOX
# ==========================================

def enclosing_bbox(boxes):

    return [
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes)
    ]


# ==========================================
# BUILD INFEASIBLE TRACKING PLAN
# ==========================================

def build_fault_fixture_viewport(viewport_id, object_ids, crop, required):
    """Construct a valid record, then inject a containment fault.

    This helper is exclusively for negative input fixtures. It never
    changes the production viewport builder or validator.
    """
    viewport = build_viewport(
        viewport_id, object_ids, crop, crop, WIDTH, HEIGHT
    )
    viewport["required_bbox"] = list(required)
    return viewport


def build_infeasible_plan(
    planner,
    metadata,
    ratio,
    mode
):

    # Start with a generated trajectory so
    # the normal trajectory schema is retained.

    trajectory = planner.generator.generate(
        1,
        SUBJECTS,
        ratio,
        planning_mode=mode
    )

    trajectory = deepcopy(trajectory)

    # If the generator already used a fallback,
    # reconstruct a deliberately invalid
    # requested tracking layout.

    if mode == "multi_subject":

        p, q = map(int, ratio.split(":"))

        k = min(WIDTH // p, HEIGHT // q)

        crop_width = p * k
        crop_height = q * k

        crop = [
            0,
            0,
            crop_width,
            crop_height
        ]

        for frame in trajectory["frames"]:

            boxes = frame.get(
                "subject_bboxes", {}
            )

            if not all(
                boxes.get(subject) is not None
                for subject in SUBJECTS
            ):
                continue

            required = enclosing_bbox([
                boxes[subject]
                for subject in SUBJECTS
            ])

            frame["layout"] = "multi_subject"

            frame["arrangement"] = None

            frame["viewports"] = [
                build_fault_fixture_viewport(
                    "main", SUBJECTS, crop, required
                )
            ]

            frame["reason"] = (
                "synthetic_infeasible_group_crop"
            )

    elif mode == "split_screen":

        # Use a structurally valid panel partition
        # but intentionally infeasible source crops.

        output_sizes = {
            "9:16": (1080, 1920),
            "16:9": (1920, 1080),
            "1:1": (1080, 1080),
            "4:5": (1080, 1350)
        }

        from math import gcd

        ow, oh = output_sizes[ratio]

        middle = oh // 2

        panels = [
            [0, 0, ow, middle],
            [0, middle, ow, oh]
        ]

        for frame in trajectory["frames"]:

            boxes = frame.get(
                "subject_bboxes", {}
            )

            if not all(
                boxes.get(subject) is not None
                for subject in SUBJECTS
            ):
                continue

            viewports = []

            for index, subject in enumerate(SUBJECTS):

                panel = panels[index]

                pw = panel[2] - panel[0]
                ph = panel[3] - panel[1]

                divisor = gcd(pw, ph)

                p = pw // divisor
                q = ph // divisor

                k = min(
                    WIDTH // p,
                    HEIGHT // q
                )

                crop = [
                    0,
                    0,
                    p * k,
                    q * k
                ]

                viewport = build_fault_fixture_viewport(
                    f"panel_{index + 1}", [subject], crop, boxes[subject]
                )

                viewport["panel_bbox"] = panel

                viewports.append(viewport)

            frame["layout"] = "split_screen"

            frame["arrangement"] = "top_bottom"

            frame["viewports"] = viewports

            frame["reason"] = (
                "synthetic_infeasible_split_crop"
            )

    trajectory["planning_mode"] = mode

    trajectory["continuous_segments"] = (
        attach_camera_motion(
            trajectory["frames"],
            FPS
        )
    )

    trajectory["motion_metrics"] = (
        summarize_motion(
            trajectory["frames"],
            FPS
        )
    )

    trajectory["layout_distribution"] = dict(
        Counter(
            frame["layout"]
            for frame in trajectory["frames"]
        )
    )

    trajectory["layout_switches"] = sum(
        previous["layout"] != current["layout"]
        for previous, current in zip(
            trajectory["frames"],
            trajectory["frames"][1:]
        )
    )

    trajectory["execution_verified"] = False
    trajectory["passed"] = False
    trajectory["validation"] = None

    return trajectory


# ==========================================
# FAULT INJECTION
# ==========================================

def inject_fault(trajectory, fault):

    candidate = deepcopy(trajectory)

    if fault is None:
        return candidate

    viewport = next(
        viewport
        for frame in candidate["frames"]
        for viewport in frame["viewports"]
    )

    x1, y1, x2, y2 = viewport["crop_bbox"]

    width = x2 - x1

    if fault == "crop_dimension_mismatch":

        viewport["crop_width"] += 10

    elif fault == "camera_center_mismatch":

        viewport["camera_center"][0] += 100

    elif fault == "negative_boundary":

        viewport["crop_bbox"] = [
            -20,
            y1,
            width - 20,
            y2
        ]

    elif fault == "right_boundary":

        source_width = candidate["source_width"]

        viewport["crop_bbox"] = [
            source_width - width + 20,
            y1,
            source_width + 20,
            y2
        ]

    elif fault == "unknown_subject":

        viewport["object_ids"] = [
            "UNKNOWN_SUBJECT"
        ]

    elif fault == "duplicate_subject":

        viewport["object_ids"] = [
            SUBJECTS[0],
            SUBJECTS[0]
        ]

    else:

        raise ValueError(
            f"Unknown fault: {fault}"
        )

    return candidate


# ==========================================
# RUN INDIVIDUAL TEST
# ==========================================

def run_test(
    planner,
    validator,
    trajectory,
    scene,
    video_info,
    name,
    expected_layout=None,
    fault=None,
    background_effect="none",
    requested_layout="auto",
    camera_preference="auto",
    preserve_context=False,
    expect_preservation=False,
    require_invalid_geometry=True,
    source="synthetic"
):

    start = time.perf_counter()

    baseline_snapshot = deepcopy(trajectory)

    test_input = inject_fault(
        trajectory,
        fault
    )

    snapshot = deepcopy(test_input)

    before = validator.validate_trajectory(
        test_input,
        scene,
        video_info
    )

    result = planner.plan_fallback(
        test_input,
        scene,
        video_info,
        requested_layout=requested_layout,
        background_effect=background_effect,
        camera_preference=camera_preference,
        preserve_context=preserve_context
    )

    final = result["trajectory"]

    successful = result["fallback_successful"]

    selected = result["selected_fallback"]

    status = result["fallback_status"]

    checks = {
        "baseline_unchanged": (
            trajectory == baseline_snapshot
        ),

        "input_unchanged": (
            test_input == snapshot
        ),

        "identity_preserved": verify_identity(
            test_input,
            final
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

    if require_invalid_geometry:

        checks["original_geometry_invalid"] = (
            before.status == ValidationStatus.FAILED
        )

    after = None

    quality = None

    if expected_layout is not None:

        checks["expected_recovery"] = (
            successful
            and selected == expected_layout
            and status == "fallback_selected"
        )

    elif expect_preservation:

        checks["expected_preservation"] = (
            not successful
            and status == "not_required"
            and before.status == ValidationStatus.PASSED
        )

    else:

        checks["expected_rejection"] = (
            not successful
            and status in {
                "fallback_not_permitted",
                "no_permitted_fallback",
                "no_feasible_fallback"
            }
        )

    if successful:

        after = validator.validate_trajectory(
            final,
            scene,
            video_info
        )

        quality = evaluate_coverage(final)

        checks["geometry_valid"] = (
            after.status == ValidationStatus.PASSED
        )

        checks["complete_coverage"] = (
            quality["coverage_percent"] == 100
            and quality["missing_frames"] == 0
        )

        checks["subjects_preserved"] = (
            Counter(final["selected_objects"])
            == Counter(trajectory["selected_objects"])
        )

        checks["consistent_layout"] = all(
            frame["layout"] == selected
            for frame in final["frames"]
        )

        checks["frame_assignments_preserved"] = all(
            Counter(
                subject
                for viewport in frame["viewports"]
                for subject in viewport["object_ids"]
            )
            == Counter(final["selected_objects"])
            for frame in final["frames"]
        )

        checks["blur_permission_preserved"] = (
            selected != "fit_with_blur"
            or background_effect == "blur"
        )

        checks["layout_preference_preserved"] = (
            requested_layout == "auto"
            or selected == requested_layout
        )

        checks["camera_policy_preserved"] = (
            camera_preference == "auto"
        )

        checks["context_preservation"] = (
            not preserve_context
            or selected == "fit_with_blur"
        )

    else:

        checks["unchanged_on_rejection"] = (
            final == test_input
        )

    candidate_errors = [
        candidate
        for candidate in result["evaluated_candidates"]
        if "error" in candidate
    ]

    checks["no_candidate_errors"] = (
        len(candidate_errors) == 0
    )

    return {
        "test_name": name,
        "source": source,
        "scene_id": scene["scene_id"],
        "aspect_ratio": trajectory["aspect_ratio"],
        "original_mode": trajectory["planning_mode"],
        "selected_objects": trajectory["selected_objects"],
        "fault": fault,
        "expected_layout": expected_layout,
        "expect_preservation": expect_preservation,
        "background_effect": background_effect,
        "requested_layout": requested_layout,
        "camera_preference": camera_preference,
        "preserve_context": preserve_context,
        "fallback_status": status,
        "fallback_successful": successful,
        "selected_fallback": selected,
        "original_validation": before.to_dict(),
        "final_validation": (
            after.to_dict()
            if after is not None else None
        ),
        "final_quality": quality,
        "blocking_error_codes": result.get(
            "blocking_error_codes", []
        ),
        "planner_error": result.get("error"),
        "evaluated_candidates": result[
            "evaluated_candidates"
        ],
        "checks": checks,
        "total_checks": len(checks),
        "passed_checks": sum(checks.values()),
        "failed_checks": [
            name
            for name, passed in checks.items()
            if not passed
        ],
        "passed": all(checks.values()),
        "processing_seconds": (
            time.perf_counter() - start
        )
    }


# ==========================================
# SYNTHETIC BENCHMARK
# ==========================================

def run_synthetic_tests():

    results = []

    validator = GeometryPlanValidator()

    with tempfile.TemporaryDirectory() as directory:

        fixture_path = (
            Path(directory) / "metadata.json"
        )

        for configuration in CONFIGURATIONS:

            metadata = build_fixture(
                configuration
            )

            fixture_path.write_text(
                json.dumps(metadata),
                encoding="utf-8"
            )

            planner = create_fixture_planner(
                fixture_path
            )

            scene = metadata["scenes"][0]

            video_info = metadata["video_info"]

            def execute(
                trajectory,
                name,
                **kwargs
            ):

                results.append(
                    run_test(
                        planner,
                        validator,
                        trajectory,
                        scene,
                        video_info,
                        name,
                        **kwargs
                    )
                )

            if configuration == "close_subjects":

                for ratio in RATIOS:

                    group = planner.generator.generate(
                        1,
                        SUBJECTS,
                        ratio,
                        planning_mode="multi_subject"
                    )

                    split = planner.generator.generate(
                        1,
                        SUBJECTS,
                        ratio,
                        planning_mode="split_screen"
                    )

                    # Validate both baseline layouts
                    # before injecting geometry faults.

                    for baseline, mode in [
                        (group, "multi_subject"),
                        (split, "split_screen")
                    ]:

                        assert all(
                            frame["layout"] == mode
                            for frame in baseline["frames"]
                        ), (
                            f"Unexpected fixture layout: "
                            f"{mode}, {ratio}"
                        )

                        assert (
                            validator.validate_trajectory(
                                baseline,
                                scene,
                                video_info
                            ).status
                            == ValidationStatus.PASSED
                        ), "Invalid synthetic baseline"

                        execute(
                            baseline,
                            f"valid_{mode}",
                            expect_preservation=True,
                            require_invalid_geometry=False
                        )

                    for fault in GEOMETRY_FAULTS:

                        execute(
                            group,
                            "group_to_split",
                            expected_layout="split_screen",
                            fault=fault
                        )

                        execute(
                            split,
                            "split_to_group",
                            expected_layout="multi_subject",
                            fault=fault
                        )

                    execute(
                        group,
                        "explicit_layout_block",
                        fault="negative_boundary",
                        requested_layout="multi_subject"
                    )

                    execute(
                        group,
                        "unknown_subject_block",
                        fault="unknown_subject",
                        background_effect="blur"
                    )

                    execute(
                        group,
                        "duplicate_subject_block",
                        fault="duplicate_subject",
                        background_effect="blur"
                    )

                    execute(
                        group,
                        "explicit_camera_block",
                        fault="negative_boundary",
                        camera_preference="static"
                    )

                    execute(
                        group,
                        "preserve_full_context",
                        expected_layout="fit_with_blur",
                        fault="negative_boundary",
                        background_effect="blur",
                        preserve_context=True
                    )

            elif configuration == "separated_subjects":

                group = build_infeasible_plan(
                    planner,
                    metadata,
                    "9:16",
                    "multi_subject"
                )

                execute(
                    group,
                    "infeasible_group_to_split",
                    expected_layout="split_screen"
                )

                split = planner.generator.generate(
                    1,
                    SUBJECTS,
                    "9:16",
                    planning_mode="split_screen"
                )

                execute(
                    split,
                    "infeasible_group_alternative_blur",
                    expected_layout="fit_with_blur",
                    fault="negative_boundary",
                    background_effect="blur"
                )

                execute(
                    split,
                    "infeasible_group_alternative_block",
                    fault="negative_boundary",
                    background_effect="none"
                )

            elif configuration == "large_subjects":

                for mode in [
                    "multi_subject",
                    "split_screen"
                ]:

                    trajectory = build_infeasible_plan(
                        planner,
                        metadata,
                        "9:16",
                        mode
                    )

                    execute(
                        trajectory,
                        f"{mode}_only_blur_feasible",
                        expected_layout="fit_with_blur",
                        background_effect="blur"
                    )

                    execute(
                        trajectory,
                        f"{mode}_blur_prohibited",
                        background_effect="none"
                    )

        # ==================================
        # MISSING EVIDENCE FIXTURE
        # ==================================

        metadata = build_fixture(
            "close_subjects",
            missing=True
        )

        fixture_path.write_text(
            json.dumps(metadata),
            encoding="utf-8"
        )

        planner = create_fixture_planner(
            fixture_path
        )

        scene = metadata["scenes"][0]

        video_info = metadata["video_info"]

        for ratio in RATIOS:

            for mode in [
                "multi_subject",
                "split_screen"
            ]:

                trajectory = planner.generator.generate(
                    1,
                    SUBJECTS,
                    ratio,
                    planning_mode=mode
                )

                assert evaluate_coverage(
                    trajectory
                )["missing_frames"] > 0

                for effect in ["none", "blur"]:

                    results.append(
                        run_test(
                            planner,
                            validator,
                            trajectory,
                            scene,
                            video_info,
                            "synthetic_missing_evidence",
                            background_effect=effect,
                            require_invalid_geometry=False
                        )
                    )

    return results


# ==========================================
# REAL EVIDENCE REGRESSION TESTS
# ==========================================

def run_real_tests():

    metadata = json.loads(
        METADATA_PATH.read_text(
            encoding="utf-8"
        )
    )

    bank = json.loads(
        TRAJECTORY_PATH.read_text(
            encoding="utf-8"
        )
    )

    scenes = {
        scene["scene_id"]: scene
        for scene in metadata["scenes"]
    }

    planner = IntelligentFallbackPlanner()

    validator = GeometryPlanValidator()

    results = []

    for trajectory in bank["trajectories"]:

        if len(trajectory["selected_objects"]) < 2:
            continue

        quality = evaluate_coverage(
            trajectory
        )

        # Only incomplete-evidence trajectories
        # are used for real abstention tests.

        if quality["missing_frames"] == 0:
            continue

        scene = scenes[trajectory["scene_id"]]

        for effect in ["none", "blur"]:

            results.append(
                run_test(
                    planner,
                    validator,
                    trajectory,
                    scene,
                    metadata["video_info"],
                    "real_missing_evidence",
                    background_effect=effect,
                    require_invalid_geometry=False,
                    source="real"
                )
            )

    return results


# ==========================================
# FINAL SUMMARY
# ==========================================

def summarize(results, elapsed):

    positive = [
        result
        for result in results
        if result["expected_layout"] is not None
    ]

    preservation = [
        result
        for result in results
        if result["expect_preservation"]
    ]

    negative = [
        result
        for result in results
        if (
            result["expected_layout"] is None
            and not result["expect_preservation"]
        )
    ]

    recovered = sum(
        result["fallback_successful"]
        for result in positive
    )

    passed = sum(
        result["passed"]
        for result in results
    )

    unsafe = sum(
        result["fallback_successful"]
        for result in negative
    )

    transitions = Counter(
        (
            result["original_mode"]
            + " -> "
            + result["selected_fallback"]
        )
        for result in positive
        if result["passed"]
        and result["fallback_successful"]
    )

    required_transitions = {
        "multi_subject -> split_screen",
        "split_screen -> multi_subject",
        "multi_subject -> fit_with_blur",
        "split_screen -> fit_with_blur"
    }

    transition_coverage = (
        required_transitions.issubset(
            transitions.keys()
        )
    )

    real = [
        result
        for result in results
        if result["source"] == "real"
    ]

    synthetic = [
        result
        for result in results
        if result["source"] == "synthetic"
    ]

    mutations = sum(
        not result["checks"]["input_unchanged"]
        or not result["checks"]["baseline_unchanged"]
        for result in results
    )

    ready = (
        bool(positive)
        and bool(negative)
        and bool(preservation)
        and bool(real)
        and passed == len(results)
        and recovered == len(positive)
        and transition_coverage
        and unsafe == 0
        and mutations == 0
    )

    return {
        "total_experiments": len(results),

        "passed_experiments": passed,

        "failed_experiments": (
            len(results) - passed
        ),

        "synthetic_experiments": len(synthetic),

        "passed_synthetic_experiments": sum(
            result["passed"]
            for result in synthetic
        ),

        "real_experiments": len(real),

        "passed_real_experiments": sum(
            result["passed"]
            for result in real
        ),

        "total_checks": sum(
            result["total_checks"]
            for result in results
        ),

        "passed_checks": sum(
            result["passed_checks"]
            for result in results
        ),

        "positive_recovery_tests": len(positive),

        "successful_recoveries": recovered,

        "positive_recovery_percent": (
            100 * recovered / len(positive)
            if positive else None
        ),

        "negative_tests": len(negative),

        "passed_negative_tests": sum(
            result["passed"]
            for result in negative
        ),

        "preservation_tests": len(preservation),

        "passed_preservation_tests": sum(
            result["passed"]
            for result in preservation
        ),

        "unsafe_acceptances": unsafe,

        "input_or_baseline_mutations": mutations,

        "successful_layout_transitions": dict(
            transitions
        ),

        "all_required_transitions_verified": (
            transition_coverage
        ),

        "status_distribution": dict(
            Counter(
                result["fallback_status"]
                for result in results
            )
        ),

        "failed_check_distribution": dict(
            Counter(
                check
                for result in results
                for check in result["failed_checks"]
            )
        ),

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "multi_subject_positive_recovery_verified": (
            ready
        ),

        "ready_for_final_recovery_benchmark": (
            ready
        ),

        "rendering_verified": False,

        "production_execution_authorized": False,

        "processing_seconds": elapsed
    }


# ==========================================
# MAIN
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 65)

    print("MULTI-SUBJECT FALLBACK BENCHMARK")

    print("=" * 65)

    synthetic = run_synthetic_tests()

    real = run_real_tests()

    results = synthetic + real

    summary = summarize(
        results,
        time.perf_counter() - start
    )

    print("\nFAILED EXPERIMENTS")

    print("-" * 65)

    failed = [
        result
        for result in results
        if not result["passed"]
    ]

    if not failed:
        print("None")

    for result in failed:

        print(
            f"{result['test_name']} | "
            f"Scene {result['scene_id']} | "
            f"{result['aspect_ratio']}"
        )

        print(
            f"  Expected: "
            f"{result['expected_layout']}"
        )

        print(
            f"  Selected: "
            f"{result['selected_fallback']}"
        )

        print(
            f"  Status: "
            f"{result['fallback_status']}"
        )

        print(
            f"  Failed checks: "
            f"{result['failed_checks']}"
        )

        print(
            f"  Blocking errors: "
            f"{result['blocking_error_codes']}"
        )

        if result["planner_error"]:

            print(
                f"  Planner error: "
                f"{result['planner_error']}"
            )

    report = {
        "schema_version": "1.0",
        "phase": "9.8.7.4",
        "benchmark": "multi_subject_fallback",
        "summary": summary,
        "synthetic_configurations": CONFIGURATIONS,
        "experiment_results": results
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nFINAL SUMMARY")

    print("=" * 65)

    print(json.dumps(summary, indent=4))

    print(
        f"\nReport saved: {REPORT_PATH}"
    )


if __name__ == "__main__":

    main()