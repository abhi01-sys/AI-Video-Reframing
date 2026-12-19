import json
import time
import math

from copy import deepcopy
from pathlib import Path
from dataclasses import asdict
from collections import Counter

from .intent_schema import UserIntent

from .structural_plan_validator import (
    StructuralPlanValidator,
    build_valid_plan
)

from .validation_controller import (
    ValidationController,
    ValidationContext,
    ValidationStage,
    ValidationStatus,
    ValidationIssue,
    StageResult,
    Severity
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

METADATA_PATH = Path(
    "output/semantic_metadata/"
    "unified_scene_metadata.json"
)

UPSTREAM_PATH = Path(
    "output/structural_validation_test.json"
)

REPORT_PATH = Path(
    "output/semantic_plan_validation_test.json"
)

STAGE = ValidationStage.SEMANTIC

MIN_SHARED_FRAMES = 3

MIN_JOINT_COVERAGE_PERCENT = 20.0

MIN_CONTINUOUS_SECONDS = 0.10


# ==========================================
# 2. GENERAL UTILITIES
# ==========================================

def load_json(path):

    if not path.exists():

        raise FileNotFoundError(
            f"Required file missing: {path}"
        )

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def normalize_label(value):

    return str(value).strip().lower()


def longest_continuous_run(frames):

    if not frames:
        return 0

    ordered = sorted(set(frames))

    longest = 1
    current = 1

    for previous, present in zip(
        ordered,
        ordered[1:]
    ):

        if present == previous + 1:

            current += 1

        else:

            current = 1

        longest = max(
            longest,
            current
        )

    return longest


# ==========================================
# 3. TEMPORAL EVIDENCE
# ==========================================

def extract_track_frames(
    obj,
    start_frame,
    end_frame
):

    frames = set()

    for record in obj.get("trajectory", []):

        frame_id = record.get("frame_id")

        if (
            type(frame_id) is int
            and start_frame <= frame_id < end_frame
        ):

            frames.add(frame_id)

    return frames


def calculate_joint_visibility(
    objects,
    start_frame,
    end_frame,
    fps
):

    total_frames = end_frame - start_frame

    if (
        not objects
        or total_frames <= 0
        or not math.isfinite(fps)
        or fps <= 0
    ):

        return {
            "shared_frames": 0,
            "coverage_percent": 0.0,
            "continuous_frames": 0,
            "continuous_seconds": 0.0,
            "compatible": False
        }

    frame_sets = [

        extract_track_frames(
            obj,
            start_frame,
            end_frame
        )

        for obj in objects
    ]

    shared = set.intersection(*frame_sets)

    coverage = (
        len(shared)
        / total_frames
        * 100
    )

    continuous = longest_continuous_run(
        shared
    )

    continuous_seconds = continuous / fps

    compatible = (
        len(shared) >= MIN_SHARED_FRAMES

        and coverage >= MIN_JOINT_COVERAGE_PERCENT

        and continuous_seconds
        >= MIN_CONTINUOUS_SECONDS
    )

    return {
        "shared_frames": len(shared),

        "coverage_percent": coverage,

        "continuous_frames": continuous,

        "continuous_seconds": continuous_seconds,

        "compatible": compatible
    }


# ==========================================
# 4. SCENE EVIDENCE INDEX
# ==========================================

class SceneEvidenceIndex:

    def __init__(self, metadata):

        self.video_info = metadata["video_info"]

        self.fps = float(
            self.video_info["fps"]
        )

        if (
            not math.isfinite(self.fps)
            or self.fps <= 0
        ):

            raise ValueError("Invalid video FPS.")

        self.scenes = {}

        for scene in metadata["scenes"]:

            scene_id = scene["scene_id"]

            if scene_id in self.scenes:

                raise ValueError(
                    f"Duplicate scene: {scene_id}"
                )

            self.scenes[scene_id] = scene

    def get_scene(self, scene_id):

        return self.scenes.get(scene_id)

    def build_context(
        self,
        scene_id,
        intent,
        attribute_verified=False
    ):

        scene = self.get_scene(scene_id)

        if scene is None:

            raise ValueError(
                f"Unknown scene: {scene_id}"
            )

        if isinstance(intent, UserIntent):

            intent = asdict(intent)

        return ValidationContext(
            user_intent=deepcopy(intent),

            scene_metadata={
                "scene": deepcopy(scene),

                "fps": self.fps,

                "attribute_verified":
                    attribute_verified
            }
        )


# ==========================================
# 5. SEMANTIC PLAN VALIDATOR
# ==========================================

class SemanticPlanValidator:

    def validate(self, plan, context):

        start = time.perf_counter()

        issues = []

        checks_performed = 0

        def check(
            condition,
            code,
            message,
            field_path,
            recoverable=False,
            severity=Severity.ERROR
        ):

            nonlocal checks_performed

            checks_performed += 1

            if not condition:

                issues.append(
                    ValidationIssue(
                        code=code,

                        message=message,

                        stage=STAGE,

                        field_path=field_path,

                        severity=severity,

                        recoverable=recoverable
                    )
                )

        intent = context.user_intent

        metadata = context.scene_metadata

        scene = metadata.get("scene")

        # ----------------------------------
        # A. Required evidence
        # ----------------------------------

        check(
            isinstance(scene, dict),
            "MISSING_SCENE_EVIDENCE",
            "Scene metadata is unavailable.",
            "scene_id"
        )

        required_intent_fields = {
            "target_category",
            "subject_mode",
            "subject_count",
            "layout_preference",
            "camera_preference",
            "background_effect",
            "aspect_ratio",
            "preserve_context"
        }

        intent_available = (
            required_intent_fields.issubset(intent)
        )

        check(
            intent_available,
            "MISSING_INTENT_EVIDENCE",
            "Required user intent fields are missing.",
            "user_intent"
        )

        if (
            not isinstance(scene, dict)
            or not intent_available
        ):

            return self.build_result(
                issues,
                checks_performed,
                start
            )

        # ----------------------------------
        # B. Scene identity
        # ----------------------------------

        check(
            plan["scene_id"] == scene["scene_id"],
            "SCENE_ID_MISMATCH",
            "Plan references a different scene.",
            "scene_id"
        )

        check(
            plan["status"] in (
                "planned",
                "fallback"
            ),
            "NON_EXECUTABLE_PLAN_STATUS",
            "Terminal plans must not enter execution.",
            "status"
        )

        check(
            not intent.get("unsupported_requests"),
            "UNSUPPORTED_USER_REQUEST",
            "User intent contains unsupported operations.",
            "user_intent"
        )

        # ----------------------------------
        # C. Object evidence
        # ----------------------------------

        objects = {}

        for obj in scene["persistent_objects"]:

            object_id = obj["object_id"]

            if object_id in objects:

                check(
                    False,
                    "DUPLICATE_METADATA_OBJECT",
                    "Duplicate object identity in metadata.",
                    "scene_metadata"
                )

            objects[object_id] = obj

        selected_ids = plan["selected_objects"]

        selected_objects = []

        for object_id in selected_ids:

            obj = objects.get(object_id)

            check(
                obj is not None,
                "UNKNOWN_OBJECT_ID",
                f"Object {object_id} does not exist.",
                "selected_objects"
            )

            if obj is None:
                continue

            selected_objects.append(obj)

            check(
                obj.get(
                    "retained_by_importance_filter"
                ) is True,
                "INELIGIBLE_OBJECT",
                f"Object {object_id} was rejected.",
                "selected_objects"
            )

            track_frames = extract_track_frames(
                obj,
                scene["start_frame"],
                scene["end_frame"]
            )

            check(
                bool(track_frames),
                "MISSING_TRACK_EVIDENCE",
                f"No valid trajectory for {object_id}.",
                "selected_objects"
            )

        # ----------------------------------
        # D. Target category
        # ----------------------------------

        category = normalize_label(
            intent["target_category"]
        )

        for obj in selected_objects:

            label = normalize_label(
                obj["label"]
            )

            check(
                category == "any"
                or label == category,
                "TARGET_CATEGORY_MISMATCH",
                f"Expected {category}, found {label}.",
                "selected_objects"
            )

        # ----------------------------------
        # E. Subject count and mode
        # ----------------------------------

        mode = intent["subject_mode"]

        count = len(selected_ids)

        requested_count = intent["subject_count"]

        if requested_count is not None:

            check(
                count == requested_count,
                "SUBJECT_COUNT_MISMATCH",
                "Selected count differs from requested count.",
                "selected_objects"
            )

        if mode == "single":

            check(
                count == 1,
                "SINGLE_SUBJECT_REQUIRED",
                "Exactly one subject is required.",
                "selected_objects"
            )

        elif mode == "multiple":

            check(
                count >= 2,
                "MULTIPLE_SUBJECTS_REQUIRED",
                "At least two subjects are required.",
                "selected_objects"
            )

        elif mode == "all":

            eligible_ids = {

                obj["object_id"]

                for obj in objects.values()

                if obj.get(
                    "retained_by_importance_filter"
                ) is True

                and (
                    category == "any"
                    or normalize_label(
                        obj["label"]
                    ) == category
                )
            }

            check(
                set(selected_ids) == eligible_ids,
                "INCOMPLETE_ALL_SUBJECT_SELECTION",
                "Not all eligible target tracks were selected.",
                "selected_objects"
            )

        elif mode == "specific":

            check(
                metadata.get(
                    "attribute_verified"
                ) is True,
                "UNVERIFIED_TARGET_ATTRIBUTE",
                "Specific target attributes are unverified.",
                "selected_objects"
            )

        elif mode != "auto":

            check(
                False,
                "UNSUPPORTED_SUBJECT_MODE",
                "Unknown subject selection mode.",
                "user_intent.subject_mode"
            )

        # ----------------------------------
        # F. Temporal compatibility
        # ----------------------------------

        if (
            count > 1
            and len(selected_objects) == count
            and plan["layout"] in (
                "multi_subject",
                "split_screen"
            )
        ):

            temporal = calculate_joint_visibility(
                selected_objects,
                scene["start_frame"],
                scene["end_frame"],
                metadata.get("fps", 0)
            )

            check(
                temporal["compatible"],
                "INSUFFICIENT_TEMPORAL_OVERLAP",
                (
                    "Selected tracks lack sufficient "
                    "joint temporal evidence."
                ),
                "selected_objects"
            )

        # ----------------------------------
        # G. Layout compatibility
        # ----------------------------------

        layout = plan["layout"]

        check(
            layout != "none",
            "MISSING_EXECUTABLE_LAYOUT",
            "Executable plans require a layout.",
            "layout"
        )

        if layout == "single_subject":

            check(
                count == 1,
                "SINGLE_LAYOUT_COUNT_MISMATCH",
                "Single-subject layout requires one object.",
                "layout"
            )

        elif layout == "multi_subject":

            check(
                count >= 2,
                "GROUP_LAYOUT_COUNT_MISMATCH",
                "Group layout requires multiple objects.",
                "layout"
            )

        elif layout == "split_screen":

            check(
                count == 2,
                "SPLIT_SCREEN_COUNT_MISMATCH",
                "Current split-screen supports two subjects.",
                "layout"
            )

        requested_layout = intent["layout_preference"]

        if requested_layout != "auto":

            check(
                layout == requested_layout,
                "REQUESTED_LAYOUT_MISMATCH",
                "Plan does not use the requested layout.",
                "layout"
            )

        # ----------------------------------
        # H. Camera compatibility
        # ----------------------------------

        camera = plan["camera_strategy"]

        if camera == "subject_tracking":

            check(
                count == 1,
                "SUBJECT_TRACKING_COUNT_MISMATCH",
                "Subject tracking requires one subject.",
                "camera_strategy"
            )

        elif camera == "group_tracking":

            check(
                count >= 2,
                "GROUP_TRACKING_COUNT_MISMATCH",
                "Group tracking requires multiple subjects.",
                "camera_strategy"
            )

        if layout == "fit_with_blur":

            check(
                camera == "static",
                "FULL_SOURCE_CAMERA_MISMATCH",
                "Full-source layout requires static camera.",
                "camera_strategy"
            )

        if camera == "static":

            check(
                plan["camera_motion"] == "static",
                "STATIC_CAMERA_MOTION_MISMATCH",
                "Static camera requires static motion.",
                "camera_motion"
            )

        requested_camera = intent["camera_preference"]

        if requested_camera == "smooth":

            check(
                plan["camera_motion"] == "smooth",
                "REQUESTED_MOTION_MISMATCH",
                "User requested smooth camera motion.",
                "camera_motion"
            )

        elif requested_camera != "auto":

            check(
                camera == requested_camera,
                "REQUESTED_CAMERA_MISMATCH",
                "Camera strategy differs from user intent.",
                "camera_strategy"
            )

        # ----------------------------------
        # I. Aspect ratio
        # ----------------------------------

        check(
            plan["aspect_ratio"] == intent["aspect_ratio"],
            "ASPECT_RATIO_MISMATCH",
            "Output ratio differs from user intent.",
            "aspect_ratio"
        )

        # ----------------------------------
        # J. Context preservation
        # ----------------------------------

        if intent["preserve_context"]:

            check(
                layout == "fit_with_blur",
                "CONTEXT_PRESERVATION_VIOLATION",
                "Explicit context preservation requires full source.",
                "layout"
            )

        # ----------------------------------
        # K. Background effect consistency
        # ----------------------------------

        requested_effect = intent["background_effect"]

        planned_effect = plan["background_effect"]

        if requested_effect != "none":

            check(
                requested_effect == planned_effect,
                "BACKGROUND_EFFECT_MISMATCH",
                "Requested effect was not preserved.",
                "background_effect"
            )

        elif planned_effect != "none":

            check(
                layout == "fit_with_blur"
                and planned_effect == "blur",
                "UNREQUESTED_BACKGROUND_EFFECT",
                "Plan introduces an unsupported extra effect.",
                "background_effect"
            )

        if layout == "fit_with_blur":

            check(
                planned_effect == "blur",
                "LAYOUT_EFFECT_CONFLICT",
                "Fit-with-blur requires a blur background.",
                "background_effect"
            )

        if (
            planned_effect == "remove"
            and intent["preserve_context"]
        ):

            check(
                False,
                "REMOVAL_CONTEXT_CONFLICT",
                "Background removal conflicts with context preservation.",
                "background_effect"
            )

        # Mask availability is intentionally
        # deferred to execution validation.

        return self.build_result(
            issues,
            checks_performed,
            start
        )

    def build_result(
        self,
        issues,
        checks_performed,
        start
    ):

        has_errors = any(
            issue.severity == Severity.ERROR

            for issue in issues
        )

        return StageResult(
            stage=STAGE,

            status=(
                ValidationStatus.FAILED

                if has_errors

                else ValidationStatus.PASSED
            ),

            issues=issues,

            checks_performed=checks_performed,

            processing_seconds=(
                time.perf_counter() - start
            ),

            message=(
                "Semantic validation failed."

                if has_errors

                else "Semantic validation passed."
            )
        )

    def __call__(self, plan, context):

        return self.validate(
            plan,
            context
        )


# ==========================================
# 6. SYNTHETIC METADATA
# ==========================================

def build_synthetic_metadata():

    def make_object(
        object_id,
        label,
        frames,
        retained=True
    ):

        return {
            "object_id": object_id,

            "label": label,

            "retained_by_importance_filter":
                retained,

            "trajectory": [

                {"frame_id": frame_id}

                for frame_id in frames
            ]
        }

    return {
        "video_info": {
            "fps": 30.0
        },

        "scenes": [
            {
                "scene_id": 1,

                "start_frame": 0,

                "end_frame": 30,

                "persistent_objects": [

                    make_object(
                        "S1_ID2",
                        "person",
                        range(0, 20)
                    ),

                    make_object(
                        "S1_ID3",
                        "person",
                        range(5, 20)
                    ),

                    make_object(
                        "S1_ID4",
                        "person",
                        range(20, 30)
                    ),

                    make_object(
                        "S1_ID5",
                        "bench",
                        range(30)
                    ),

                    make_object(
                        "S1_ID6",
                        "person",
                        range(30),
                        retained=False
                    )
                ]
            }
        ]
    }


# ==========================================
# 7. TEST UTILITIES
# ==========================================

def build_intent(**changes):

    intent = asdict(
        UserIntent(
            original_instruction="Focus on a person."
        )
    )

    intent.update({
        "target_category": "person",
        "subject_mode": "single",
        "subject_count": 1
    })

    intent.update(changes)

    return intent


def build_group_plan():

    plan = build_valid_plan()

    plan.update({
        "layout": "multi_subject",

        "selected_objects": [
            "S1_ID2",
            "S1_ID3"
        ],

        "camera_strategy": "group_tracking"
    })

    return plan


def evaluate_case(
    validator,
    name,
    plan,
    context,
    expected_valid,
    expected_code=None
):

    plan_snapshot = deepcopy(plan)

    context_snapshot = deepcopy(context)

    result = validator.validate(
        plan,
        context
    )

    actual_valid = (
        result.status == ValidationStatus.PASSED
    )

    codes = [
        issue.code
        for issue in result.errors
    ]

    passed = (
        actual_valid == expected_valid

        and (
            expected_code is None
            or expected_code in codes
        )

        and plan == plan_snapshot

        and context == context_snapshot
    )

    return {
        "name": name,

        "expected_valid": expected_valid,

        "actual_valid": actual_valid,

        "expected_error_code": expected_code,

        "actual_error_codes": codes,

        "passed": passed,

        "validation": result.to_dict()
    }


# ==========================================
# 8. OFFLINE SEMANTIC TESTS
# ==========================================

def run_offline_tests(validator):

    index = SceneEvidenceIndex(
        build_synthetic_metadata()
    )

    results = []

    def test(
        name,
        expected_valid=False,
        expected_code=None,
        plan_changes=None,
        intent_changes=None,
        group=False
    ):

        plan = (
            build_group_plan()

            if group

            else build_valid_plan()
        )

        intent = build_intent()

        if group:

            intent.update({
                "subject_mode": "multiple",
                "subject_count": 2
            })

        plan.update(plan_changes or {})

        intent.update(intent_changes or {})

        context = index.build_context(
            1,
            intent
        )

        results.append(
            evaluate_case(
                validator,
                name,
                plan,
                context,
                expected_valid,
                expected_code
            )
        )

    test(
        "valid_single_subject",
        expected_valid=True
    )

    test(
        "valid_multi_subject",
        expected_valid=True,
        group=True
    )

    test(
        "unknown_object",
        expected_code="UNKNOWN_OBJECT_ID",
        plan_changes={
            "selected_objects": ["UNKNOWN"]
        }
    )

    test(
        "wrong_scene",
        expected_code="SCENE_ID_MISMATCH",
        plan_changes={"scene_id": 2}
    )

    test(
        "rejected_track",
        expected_code="INELIGIBLE_OBJECT",
        plan_changes={
            "selected_objects": ["S1_ID6"]
        }
    )

    test(
        "wrong_category",
        expected_code="TARGET_CATEGORY_MISMATCH",
        plan_changes={
            "selected_objects": ["S1_ID5"]
        }
    )

    test(
        "valid_bench_target",
        expected_valid=True,
        plan_changes={
            "selected_objects": ["S1_ID5"]
        },
        intent_changes={
            "target_category": "bench"
        }
    )

    test(
        "wrong_subject_count",
        expected_code="SUBJECT_COUNT_MISMATCH",
        intent_changes={
            "subject_count": 2
        }
    )

    test(
        "single_mode_violation",
        expected_code="SINGLE_SUBJECT_REQUIRED",
        group=True,
        intent_changes={
            "subject_mode": "single",
            "subject_count": None
        }
    )

    test(
        "multiple_mode_violation",
        expected_code="MULTIPLE_SUBJECTS_REQUIRED",
        intent_changes={
            "subject_mode": "multiple",
            "subject_count": None
        }
    )

    test(
        "non_overlapping_subjects",
        expected_code="INSUFFICIENT_TEMPORAL_OVERLAP",
        group=True,
        plan_changes={
            "selected_objects": [
                "S1_ID2",
                "S1_ID4"
            ]
        }
    )

    test(
        "wrong_single_layout",
        expected_code="SINGLE_LAYOUT_COUNT_MISMATCH",
        group=True,
        plan_changes={
            "layout": "single_subject"
        }
    )

    test(
        "wrong_group_layout",
        expected_code="GROUP_LAYOUT_COUNT_MISMATCH",
        plan_changes={
            "layout": "multi_subject"
        }
    )

    test(
        "wrong_split_count",
        expected_code="SPLIT_SCREEN_COUNT_MISMATCH",
        plan_changes={
            "layout": "split_screen"
        }
    )

    test(
        "valid_split_screen",
        expected_valid=True,
        group=True,
        plan_changes={
            "layout": "split_screen"
        }
    )

    test(
        "requested_layout_mismatch",
        expected_code="REQUESTED_LAYOUT_MISMATCH",
        intent_changes={
            "layout_preference": "fit_with_blur"
        }
    )

    test(
        "group_tracking_single_subject",
        expected_code="GROUP_TRACKING_COUNT_MISMATCH",
        plan_changes={
            "camera_strategy": "group_tracking"
        }
    )

    test(
        "wrong_aspect_ratio",
        expected_code="ASPECT_RATIO_MISMATCH",
        plan_changes={
            "aspect_ratio": "16:9"
        }
    )

    test(
        "context_not_preserved",
        expected_code="CONTEXT_PRESERVATION_VIOLATION",
        intent_changes={
            "preserve_context": True
        }
    )

    test(
        "valid_context_preservation",
        expected_valid=True,
        plan_changes={
            "layout": "fit_with_blur",
            "camera_strategy": "static",
            "camera_motion": "static",
            "background_effect": "blur"
        },
        intent_changes={
            "preserve_context": True
        }
    )

    test(
        "requested_effect_missing",
        expected_code="BACKGROUND_EFFECT_MISMATCH",
        intent_changes={
            "background_effect": "remove"
        }
    )

    test(
        "unrequested_effect",
        expected_code="UNREQUESTED_BACKGROUND_EFFECT",
        plan_changes={
            "background_effect": "remove"
        }
    )

    test(
        "layout_effect_conflict",
        expected_code="LAYOUT_EFFECT_CONFLICT",
        plan_changes={
            "layout": "fit_with_blur",
            "camera_strategy": "static",
            "camera_motion": "static"
        }
    )

    test(
        "unverified_specific_target",
        expected_code="UNVERIFIED_TARGET_ATTRIBUTE",
        intent_changes={
            "subject_mode": "specific"
        }
    )

    test(
        "terminal_plan_rejected",
        expected_code="NON_EXECUTABLE_PLAN_STATUS",
        plan_changes={
            "status": "target_not_found"
        }
    )

    test(
        "incomplete_all_selection",
        expected_code="INCOMPLETE_ALL_SUBJECT_SELECTION",
        intent_changes={
            "subject_mode": "all",
            "subject_count": None
        }
    )

    test(
        "unsupported_request",
        expected_code="UNSUPPORTED_USER_REQUEST",
        intent_changes={
            "unsupported_requests": [
                "Unsupported operation"
            ]
        }
    )

    test(
        "static_camera_motion_conflict",
        expected_code="STATIC_CAMERA_MOTION_MISMATCH",
        plan_changes={
            "camera_strategy": "static"
        }
    )

    test(
        "requested_camera_mismatch",
        expected_code="REQUESTED_CAMERA_MISMATCH",
        intent_changes={
            "camera_preference": "static"
        }
    )

    test(
        "requested_smooth_motion_missing",
        expected_code="REQUESTED_MOTION_MISMATCH",
        plan_changes={
            "camera_motion": "static"
        },
        intent_changes={
            "camera_preference": "smooth"
        }
    )

    # Missing evidence must block validation.

    results.append(
        evaluate_case(
            validator,
            "missing_scene_evidence",
            build_valid_plan(),
            ValidationContext(
                user_intent=build_intent()
            ),
            False,
            "MISSING_SCENE_EVIDENCE"
        )
    )

    return results


# ==========================================
# 9. REAL METADATA TESTS
# ==========================================

def run_real_tests(validator, index):

    results = []

    for scene_id, scene in index.scenes.items():

        primary = scene.get("primary_object")

        if not isinstance(primary, str):

            raise ValueError(
                f"Unexpected primary object in scene {scene_id}"
            )

        intent = build_intent()

        context = index.build_context(
            scene_id,
            intent
        )

        plan = build_valid_plan()

        plan.update({
            "scene_id": scene_id,

            "selected_objects": [primary]
        })

        results.append(
            evaluate_case(
                validator,
                f"scene_{scene_id}_valid_primary",
                plan,
                context,
                True
            )
        )

        invalid = deepcopy(plan)

        invalid["selected_objects"] = [
            f"S{scene_id}_UNKNOWN"
        ]

        results.append(
            evaluate_case(
                validator,
                f"scene_{scene_id}_unknown_object",
                invalid,
                context,
                False,
                "UNKNOWN_OBJECT_ID"
            )
        )

        invalid = deepcopy(plan)

        invalid["aspect_ratio"] = "16:9"

        results.append(
            evaluate_case(
                validator,
                f"scene_{scene_id}_wrong_ratio",
                invalid,
                context,
                False,
                "ASPECT_RATIO_MISMATCH"
            )
        )

        invalid = deepcopy(plan)

        invalid["background_effect"] = "remove"

        results.append(
            evaluate_case(
                validator,
                f"scene_{scene_id}_unrequested_effect",
                invalid,
                context,
                False,
                "UNREQUESTED_BACKGROUND_EFFECT"
            )
        )

    return results


# ==========================================
# 10. CONTROLLER INTEGRATION
# ==========================================

def run_integration_tests(validator):

    controller = ValidationController()

    controller.register_validator(
        ValidationStage.STRUCTURAL,
        StructuralPlanValidator()
    )

    controller.register_validator(
        ValidationStage.SEMANTIC,
        validator
    )

    index = SceneEvidenceIndex(
        build_synthetic_metadata()
    )

    context = index.build_context(
        1,
        build_intent()
    )

    valid = build_valid_plan()

    valid_result = controller.validate(
        valid,
        context
    )

    invalid_semantic = deepcopy(valid)

    invalid_semantic["selected_objects"] = [
        "UNKNOWN"
    ]

    semantic_result = controller.validate(
        invalid_semantic,
        context
    )

    invalid_structural = deepcopy(valid)

    invalid_structural["scene_id"] = "1"

    structural_result = controller.validate(
        invalid_structural,
        context
    )

    tests = {
        "two_validators_registered":
            len(controller.validators) == 2,

        "valid_plan_passes_two_stages":
            valid_result["passed_stages"] == 2,

        "geometry_pending":
            valid_result["blocked_by"] == "geometry",

        "incomplete_gate_blocked":
            not valid_result["validation_gate_passed"],

        "semantic_error_blocked":
            semantic_result["blocked_by"] == "semantic",

        "structural_pass_before_semantic_failure":
            semantic_result["passed_stages"] == 1,

        "semantic_error_propagated":
            any(
                error["code"] == "UNKNOWN_OBJECT_ID"

                for error in semantic_result["errors"]
            ),

        "structural_error_blocked":
            structural_result["blocked_by"] == "structural",

        "semantic_skipped_on_structural_failure":
            structural_result["skipped_stages"] == 3,

        "execution_disabled":
            all(
                not result["execution_authorized"]

                for result in [
                    valid_result,
                    semantic_result,
                    structural_result
                ]
            )
    }

    return {
        "tests": tests,

        "valid_result": valid_result,

        "semantic_failure": semantic_result,

        "structural_failure": structural_result
    }


# ==========================================
# 11. UPSTREAM READINESS
# ==========================================

def verify_upstream():

    report = load_json(UPSTREAM_PATH)

    if report.get("phase") != "9.8.2":

        raise ValueError(
            "Incorrect upstream report phase."
        )

    summary = report["summary"]

    if (
        summary.get(
            "structural_validation_passed"
        ) is not True

        or summary.get(
            "ready_for_semantic_validation"
        ) is not True
    ):

        raise RuntimeError(
            "Structural validation has not passed."
        )

    return True


# ==========================================
# 12. MAIN BENCHMARK
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 60)
    print("SEMANTIC PLAN VALIDATION")
    print("=" * 60)

    upstream_ready = verify_upstream()

    metadata = load_json(METADATA_PATH)

    index = SceneEvidenceIndex(metadata)

    validator = SemanticPlanValidator()

    offline = run_offline_tests(
        validator
    )

    real = run_real_tests(
        validator,
        index
    )

    integration = run_integration_tests(
        validator
    )

    all_cases = offline + real

    for result in all_cases:

        print(
            f"{result['name']}: "
            f"{'PASS' if result['passed'] else 'FAIL'}"
        )

    print("\nINTEGRATION TESTS")

    for name, passed in integration["tests"].items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    valid_cases = [
        result

        for result in all_cases

        if result["expected_valid"]
    ]

    invalid_cases = [
        result

        for result in all_cases

        if not result["expected_valid"]
    ]

    accepted_valid = sum(
        result["actual_valid"]

        for result in valid_cases
    )

    rejected_invalid = sum(
        not result["actual_valid"]

        for result in invalid_cases
    )

    error_distribution = Counter(

        code

        for result in all_cases

        for code in result["actual_error_codes"]
    )

    total_checks = sum(

        result["validation"]["checks_performed"]

        for result in all_cases
    )

    passed = (
        upstream_ready

        and all(
            result["passed"]
            for result in all_cases
        )

        and all(
            integration["tests"].values()
        )
    )

    summary = {
        "scenes": len(index.scenes),

        "offline_tests": len(offline),

        "passed_offline_tests": sum(
            result["passed"]
            for result in offline
        ),

        "real_metadata_tests": len(real),

        "passed_real_metadata_tests": sum(
            result["passed"]
            for result in real
        ),

        "integration_tests": len(
            integration["tests"]
        ),

        "passed_integration_tests": sum(
            integration["tests"].values()
        ),

        "total_semantic_checks": total_checks,

        "valid_test_cases": len(valid_cases),

        "accepted_valid_cases": accepted_valid,

        "invalid_test_cases": len(invalid_cases),

        "rejected_invalid_cases": rejected_invalid,

        "valid_acceptance_percent": (
            accepted_valid / len(valid_cases) * 100
        ),

        "invalid_rejection_percent": (
            rejected_invalid / len(invalid_cases) * 100
        ),

        "production_validators_registered": 2,

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "production_execution_authorized": False,

        "rendering_verified": False,

        "semantic_validation_passed": passed,

        "ready_for_geometry_validation": passed,

        "processing_seconds": (
            time.perf_counter() - start
        )
    }

    report = {
        "schema_version": "1.0",

        "phase": "9.8.3",

        "configuration": {
            "min_shared_frames":
                MIN_SHARED_FRAMES,

            "min_joint_coverage_percent":
                MIN_JOINT_COVERAGE_PERCENT,

            "min_continuous_seconds":
                MIN_CONTINUOUS_SECONDS
        },

        "summary": summary,

        "error_distribution":
            dict(error_distribution),

        "offline_results": offline,

        "real_metadata_results": real,

        "integration_results": integration,

        "limitations": [
            "Validation uses cached metadata.",

            "Object labels are not independently verified.",

            "Physical identity is not established.",

            "Specific attributes require verified evidence.",

            "All-subject mode refers to eligible tracks.",

            "Temporal overlap does not establish crop feasibility.",

            "Segmentation mask files are not checked.",

            "Actual rendering remains unverified."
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

    print("\nFINAL SUMMARY")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print(f"\nReport saved: {REPORT_PATH}")

    if not passed:

        raise SystemExit(1)

    return report


if __name__ == "__main__":

    main()