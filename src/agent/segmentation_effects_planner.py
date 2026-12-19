import json
import time

from pathlib import Path
from collections import Counter


# ==========================================
# 1. CONFIGURATION
# ==========================================

METADATA_PATH = Path(
    "output/semantic_metadata/unified_scene_metadata.json"
)

TRAJECTORY_PATH = Path(
    "output/final_camera_trajectories.json"
)

BLUR_PATH = Path(
    "output/background_blur_test.json"
)

REPORT_PATH = Path(
    "output/segmentation_effects_test.json"
)

EFFECTS = ("none", "blur", "remove")

DEFAULT_FEATHER_RADIUS = 3

# Recognized explicit mask success indicators.
# Unknown statuses are treated as unavailable.
SUCCESS_STATUSES = {
    "success",
    "segmented",
    "available",
    "mask_available",
    "mask_generated",
    "valid",
    "ok"
}


# ==========================================
# 2. EXPERIMENT IDENTIFICATION
# ==========================================

def experiment_key(result):

    return (
        result["scene_id"],
        result["aspect_ratio"],
        result["planning_mode"],
        tuple(result["selected_objects"])
    )


def index_results(results):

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
# 3. MASK EVIDENCE VALIDATION
# ==========================================

def mask_evidence_available(record):

    if not isinstance(record, dict):
        return False

    # Explicit negative evidence takes priority.
    for field in (
        "mask_available",
        "has_mask",
        "mask_generated"
    ):

        if record.get(field) is False:
            return False

    status = record.get(
        "status",
        record.get("mask_status", "")
    )

    if isinstance(status, str):

        status = status.strip().lower()

        if status in {
            "failed",
            "missing",
            "error",
            "empty_mask",
            "not_available",
            "skipped"
        }:
            return False

    for field in (
        "mask_available",
        "has_mask",
        "mask_generated"
    ):

        if record.get(field) is True:
            return True

    return (
        isinstance(status, str)
        and status in SUCCESS_STATUSES
    )


# ==========================================
# 4. SEGMENTATION EVIDENCE INDEX
# ==========================================

class SegmentationEvidenceIndex:

    def __init__(self, metadata):

        self.video_info = metadata["video_info"]

        self.scenes = {}

        self.mask_index = {}

        self.status_distribution = Counter()

        self.total_records = 0

        self.recognized_records = 0

        for scene in metadata["scenes"]:

            scene_id = scene["scene_id"]

            if scene_id in self.scenes:
                raise ValueError(
                    "Duplicate scene ID."
                )

            self.scenes[scene_id] = scene

            segmentation = scene.get(
                "segmentation"
            ) or {}

            segmented_object = segmentation.get(
                "segmented_object"
            )

            records = segmentation.get(
                "frames", []
            )

            if not isinstance(records, list):
                raise ValueError(
                    "Expected segmentation frame list."
                )

            for record in records:

                self.total_records += 1

                status = record.get(
                    "status",
                    record.get(
                        "mask_status",
                        "unspecified"
                    )
                )

                self.status_distribution[
                    str(status)
                ] += 1

                frame_id = record.get("frame_id")

                if type(frame_id) is not int:
                    raise ValueError(
                        "Invalid segmentation frame ID."
                    )

                if not (
                    scene["start_frame"]
                    <= frame_id
                    < scene["end_frame"]
                ):
                    raise ValueError(
                        "Segmentation frame outside scene."
                    )

                object_id = record.get(
                    "object_id",
                    segmented_object
                )

                if not isinstance(object_id, str):
                    continue

                if not object_id:
                    continue

                key = (
                    scene_id,
                    frame_id,
                    object_id
                )

                if key in self.mask_index:
                    raise ValueError(
                        f"Duplicate mask evidence: {key}"
                    )

                available = mask_evidence_available(
                    record
                )

                if available:
                    self.recognized_records += 1

                self.mask_index[key] = {
                    "scene_id": scene_id,

                    "frame_id": frame_id,

                    "object_id": object_id,

                    "metadata_available": available,

                    "source_status": status,

                    "mask_path": record.get(
                        "mask_path"
                    ),

                    "mask_file_verified": False,

                    "mask_quality_verified": False
                }


    def get_evidence(
        self,
        scene_id,
        frame_id,
        object_id
    ):

        key = (
            scene_id,
            frame_id,
            object_id
        )

        return self.mask_index.get(key)


    def evaluate_subjects(
        self,
        scene_id,
        frame_id,
        selected_objects
    ):

        available_objects = []

        missing_objects = []

        mask_references = []

        for object_id in selected_objects:

            evidence = self.get_evidence(
                scene_id,
                frame_id,
                object_id
            )

            if (
                evidence is not None
                and evidence["metadata_available"]
            ):

                available_objects.append(
                    object_id
                )

                mask_references.append(
                    dict(evidence)
                )

            else:

                missing_objects.append(
                    object_id
                )

        return {
            "available_objects":
                available_objects,

            "missing_objects":
                missing_objects,

            "mask_references":
                mask_references,

            "all_masks_available": (
                bool(selected_objects)
                and not missing_objects
            ),

            "mask_files_verified": False
        }


# ==========================================
# 5. BUILD CONDITIONAL EFFECT PLAN
# ==========================================

def build_effect_plan(
    requested_effect,
    selected_objects,
    mask_references,
    feather_radius=DEFAULT_FEATHER_RADIUS
):

    if requested_effect not in ("blur", "remove"):
        raise ValueError(
            "Unsupported segmentation effect."
        )

    if (
        type(feather_radius) is not int
        or feather_radius < 0
    ):
        raise ValueError(
            "Invalid feather radius."
        )

    reference_ids = [
        reference["object_id"]
        for reference in mask_references
    ]

    if (
        not selected_objects
        or len(reference_ids) != len(selected_objects)
        or set(reference_ids) != set(selected_objects)
    ):
        raise ValueError(
            "Incomplete subject mask evidence."
        )

    if not all(
        reference["metadata_available"]
        for reference in mask_references
    ):
        raise ValueError(
            "Unavailable mask evidence."
        )

    return {
        "effect_type": (
            "selective_background_blur"

            if requested_effect == "blur"

            else "background_removal"
        ),

        "selected_objects":
            list(selected_objects),

        "mask_references":
            mask_references,

        "mask_combination": (
            "union"

            if len(selected_objects) > 1

            else "single_mask"
        ),

        "mask_coordinate_space":
            "source_frame",

        "mask_resize_interpolation":
            "nearest_neighbor_for_binary_mask",

        "mask_feather_radius":
            feather_radius,

        "foreground_source":
            "original_source_frame",

        "background_source": (
            "gaussian_blurred_source_frame"

            if requested_effect == "blur"

            else "transparent"
        ),

        "output_channels": (
            "RGB"

            if requested_effect == "blur"

            else "RGBA"
        ),

        "compositing_method":
            "alpha_compositing",

        "apply_before_viewport_transform":
            True,

        "requires_mask_loading":
            True,

        "requires_mask_shape_validation":
            True,

        "requires_nonempty_mask":
            True,

        "mask_files_verified":
            False,

        "execution_ready":
            False,

        "rendering_verified":
            False
    }


# ==========================================
# 6. FRAME-LEVEL EFFECT PLANNER
# ==========================================

class SegmentationEffectsPlanner:

    def __init__(self, evidence_index):

        self.evidence_index = evidence_index


    def plan_frame(
        self,
        scene_id,
        frame,
        blur_frame,
        requested_effect
    ):

        if requested_effect not in EFFECTS:
            raise ValueError(
                "Invalid requested effect."
            )

        if (
            frame["frame_id"]
            != blur_frame["frame_id"]
        ):
            raise ValueError(
                "Frame identity mismatch."
            )

        if frame["layout"] != blur_frame["layout"]:
            raise ValueError(
                "Layout identity mismatch."
            )

        selected = frame["selected_objects"]

        if len(selected) != len(set(selected)):
            raise ValueError(
                "Duplicate selected subjects."
            )

        evidence = (
            self.evidence_index.evaluate_subjects(
                scene_id,
                frame["frame_id"],
                selected
            )
        )

        result = {
            "frame_id": frame["frame_id"],

            "layout": frame["layout"],

            "selected_objects":
                list(selected),

            "requested_effect":
                requested_effect,

            "mask_evidence":
                evidence,

            "effect_status": None,

            "segmentation_effect_plan": None,

            "existing_layout_effect":
                blur_frame["effect_plan"],

            "fallback_policy":
                "preserve_existing_layout",

            "camera_modified": False,

            "rendering_verified": False
        }

        # Missing subject geometry.
        if frame["layout"] == "none":

            result["effect_status"] = (
                "missing_geometry"
            )

            return result

        # No segmentation effect requested.
        if requested_effect == "none":

            result["effect_status"] = (
                "not_requested"
            )

            return result

        # Do not partially remove the background
        # when any selected subject lacks a mask.
        if not evidence["all_masks_available"]:

            result["effect_status"] = (
                "insufficient_mask_evidence"
            )

            return result

        # Background removal conflicts with an
        # existing opaque fit-with-blur canvas.
        # Defer this decision to layout selection.
        if (
            requested_effect == "remove"
            and frame["layout"] == "fit_with_blur"
        ):

            result["effect_status"] = (
                "layout_effect_conflict"
            )

            return result

        result["segmentation_effect_plan"] = (
            build_effect_plan(
                requested_effect,
                selected,
                evidence["mask_references"]
            )
        )

        result["effect_status"] = (
            "conditionally_planned"
        )

        return result


    # ======================================
    # 7. SCENE-LEVEL EFFECT PLANNING
    # ======================================

    def plan_trajectory(
        self,
        trajectory,
        blur_result,
        requested_effect
    ):

        start = time.perf_counter()

        if not trajectory["passed"]:
            raise ValueError(
                "Upstream trajectory failed."
            )

        if not blur_result["passed"]:
            raise ValueError(
                "Upstream blur planning failed."
            )

        if (
            experiment_key(trajectory)
            != experiment_key(blur_result)
        ):
            raise ValueError(
                "Experiment identity mismatch."
            )

        camera_frames = trajectory["frames"]

        blur_frames = blur_result["frames"]

        if len(camera_frames) != len(blur_frames):
            raise ValueError(
                "Frame count mismatch."
            )

        frames = []

        for frame, blur_frame in zip(
            camera_frames,
            blur_frames
        ):

            planned = self.plan_frame(
                trajectory["scene_id"],
                frame,
                blur_frame,
                requested_effect
            )

            frames.append(planned)

        distribution = Counter(
            frame["effect_status"]
            for frame in frames
        )

        valid_geometry_frames = [
            frame for frame in frames
            if frame["layout"] != "none"
        ]

        complete_mask_frames = sum(
            frame["mask_evidence"][
                "all_masks_available"
            ]

            for frame in valid_geometry_frames
        )

        eligible_frames = len(
            valid_geometry_frames
        )

        result = {
            "scene_id":
                trajectory["scene_id"],

            "aspect_ratio":
                trajectory["aspect_ratio"],

            "planning_mode":
                trajectory["planning_mode"],

            "selected_objects":
                trajectory["selected_objects"],

            "requested_effect":
                requested_effect,

            "total_frames":
                len(frames),

            "valid_geometry_frames":
                eligible_frames,

            "complete_mask_evidence_frames":
                complete_mask_frames,

            "mask_evidence_coverage_percent": (
                100 * complete_mask_frames
                / eligible_frames

                if eligible_frames

                else None
            ),

            "conditionally_planned_frames":
                distribution["conditionally_planned"],

            "insufficient_mask_frames":
                distribution["insufficient_mask_evidence"],

            "layout_conflict_frames":
                distribution["layout_effect_conflict"],

            "effect_status_distribution":
                dict(distribution),

            "camera_modified": False,

            "execution_verified": False,

            "frames": frames
        }

        result["validation"] = validate_result(
            result,
            trajectory,
            blur_result
        )

        result["passed"] = (
            result["validation"]["passed"]
        )

        result["processing_seconds"] = (
            time.perf_counter() - start
        )

        return result


# ==========================================
# 8. VALIDATION
# ==========================================

def validate_result(
    result,
    trajectory,
    blur_result
):

    total_checks = 0
    passed_checks = 0

    errors = []

    def check(condition, name, frame_id=None):

        nonlocal total_checks, passed_checks

        total_checks += 1

        if condition:

            passed_checks += 1

        else:

            errors.append({
                "frame_id": frame_id,
                "check": name
            })

    check(
        len(result["frames"])
        == len(trajectory["frames"]),
        "frame_count_preserved"
    )

    for planned, original, blur_frame in zip(
        result["frames"],
        trajectory["frames"],
        blur_result["frames"]
    ):

        frame_id = original["frame_id"]

        check(
            planned["frame_id"] == frame_id,
            "frame_identity_preserved",
            frame_id
        )

        check(
            planned["layout"] == original["layout"],
            "layout_preserved",
            frame_id
        )

        check(
            planned["selected_objects"]
            == original["selected_objects"],
            "selected_subjects_preserved",
            frame_id
        )

        check(
            planned["existing_layout_effect"]
            == blur_frame["effect_plan"],
            "existing_effect_preserved",
            frame_id
        )

        check(
            planned["camera_modified"] is False,
            "camera_not_modified",
            frame_id
        )

        effect = planned[
            "segmentation_effect_plan"
        ]

        evidence = planned["mask_evidence"]

        status = planned["effect_status"]

        if original["layout"] == "none":

            check(
                status == "missing_geometry",
                "missing_geometry_abstention",
                frame_id
            )

        elif planned["requested_effect"] == "none":

            check(
                status == "not_requested",
                "no_unrequested_effect",
                frame_id
            )

        elif not evidence["all_masks_available"]:

            check(
                status == "insufficient_mask_evidence",
                "missing_mask_abstention",
                frame_id
            )

        elif (
            planned["requested_effect"] == "remove"
            and original["layout"] == "fit_with_blur"
        ):

            check(
                status == "layout_effect_conflict",
                "layout_conflict_detected",
                frame_id
            )

        else:

            check(
                status == "conditionally_planned",
                "supported_effect_planned",
                frame_id
            )

        check(
            (effect is not None)
            == (status == "conditionally_planned"),
            "effect_status_consistency",
            frame_id
        )

        if effect is None:
            continue

        check(
            evidence["all_masks_available"],
            "complete_mask_evidence",
            frame_id
        )

        reference_ids = {
            ref["object_id"]

            for ref in effect["mask_references"]
        }

        check(
            reference_ids
            == set(original["selected_objects"]),
            "mask_subject_identity",
            frame_id
        )

        check(
            all(
                ref["frame_id"] == frame_id
                and ref["scene_id"] == result["scene_id"]
                and ref["metadata_available"]

                for ref in effect["mask_references"]
            ),
            "mask_frame_identity",
            frame_id
        )

        check(
            effect["mask_files_verified"] is False,
            "mask_verification_not_claimed",
            frame_id
        )

        check(
            effect["execution_ready"] is False,
            "execution_not_claimed",
            frame_id
        )

        check(
            effect["rendering_verified"] is False,
            "rendering_not_claimed",
            frame_id
        )

        expected_channels = (
            "RGBA"

            if planned["requested_effect"] == "remove"

            else "RGB"
        )

        check(
            effect["output_channels"]
            == expected_channels,
            "correct_output_channels",
            frame_id
        )

    return {
        "total_checks": total_checks,

        "passed_checks": passed_checks,

        "errors": errors,

        "passed": not errors
    }


# ==========================================
# 9. OFFLINE TESTS
# ==========================================

def run_offline_tests():

    tests = {
        "explicit_available_mask":
            mask_evidence_available({
                "mask_available": True
            }),

        "explicit_missing_mask":
            not mask_evidence_available({
                "mask_available": False
            }),

        "successful_status":
            mask_evidence_available({
                "status": "success"
            }),

        "unknown_status":
            not mask_evidence_available({
                "status": "unknown"
            }),

        "negative_evidence_priority":
            not mask_evidence_available({
                "status": "success",
                "mask_available": False
            }),

        "empty_record":
            not mask_evidence_available({}),

        "failed_mask":
            not mask_evidence_available({
                "status": "failed"
            })
    }

    metadata = {
        "video_info": {
            "width": 1920,
            "height": 1140
        },

        "scenes": [
            {
                "scene_id": 1,

                "start_frame": 0,

                "end_frame": 3,

                "segmentation": {
                    "segmented_object": "S1_ID1",

                    "frames": [
                        {
                            "frame_id": 0,
                            "mask_available": True
                        },
                        {
                            "frame_id": 1,
                            "mask_available": False
                        }
                    ]
                }
            }
        ]
    }

    index = SegmentationEvidenceIndex(metadata)

    planner = SegmentationEffectsPlanner(index)

    frame = {
        "frame_id": 0,

        "layout": "single_subject",

        "selected_objects": ["S1_ID1"]
    }

    blur_frame = {
        "frame_id": 0,

        "layout": "single_subject",

        "effect_plan": None
    }

    blur = planner.plan_frame(
        1, frame, blur_frame, "blur"
    )

    remove = planner.plan_frame(
        1, frame, blur_frame, "remove"
    )

    none = planner.plan_frame(
        1, frame, blur_frame, "none"
    )

    tests["selective_blur_planned"] = (
        blur["effect_status"]
        == "conditionally_planned"
    )

    tests["background_removal_planned"] = (
        remove["effect_status"]
        == "conditionally_planned"
    )

    tests["rgba_output"] = (
        remove["segmentation_effect_plan"][
            "output_channels"
        ] == "RGBA"
    )

    tests["no_effect_requested"] = (
        none["effect_status"]
        == "not_requested"
    )

    tests["no_execution_claim"] = (
        blur["segmentation_effect_plan"][
            "execution_ready"
        ] is False
    )

    multi_frame = {
        **frame,

        "selected_objects": [
            "S1_ID1",
            "S1_ID2"
        ]
    }

    multi = planner.plan_frame(
        1, multi_frame, blur_frame, "remove"
    )

    tests["incomplete_multi_subject_masks"] = (
        multi["effect_status"]
        == "insufficient_mask_evidence"
    )

    missing = planner.plan_frame(
        1,

        {**frame, "frame_id": 1},

        {**blur_frame, "frame_id": 1},

        "blur"
    )

    tests["missing_mask_fallback"] = (
        missing["effect_status"]
        == "insufficient_mask_evidence"
    )

    absent = planner.plan_frame(
        1,

        {**frame, "frame_id": 2},

        {**blur_frame, "frame_id": 2},

        "blur"
    )

    tests["absent_record_fallback"] = (
        absent["effect_status"]
        == "insufficient_mask_evidence"
    )

    conflict = planner.plan_frame(
        1,

        {**frame, "layout": "fit_with_blur"},

        {
            **blur_frame,

            "layout": "fit_with_blur",

            "effect_plan": {
                "effect_type": "fit_with_blur"
            }
        },

        "remove"
    )

    tests["opaque_canvas_conflict"] = (
        conflict["effect_status"]
        == "layout_effect_conflict"
    )

    missing_geometry = planner.plan_frame(
        1,

        {**frame, "layout": "none"},

        {**blur_frame, "layout": "none"},

        "blur"
    )

    tests["missing_geometry_abstention"] = (
        missing_geometry["effect_status"]
        == "missing_geometry"
    )

    references = [
        {
            "object_id": object_id,

            "metadata_available": True
        }

        for object_id in ("A", "B")
    ]

    union_plan = build_effect_plan(
        "blur",
        ["A", "B"],
        references
    )

    tests["multi_subject_mask_union"] = (
        union_plan["mask_combination"]
        == "union"
    )

    for name, passed in tests.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    return tests


# ==========================================
# 10. AGGREGATE RESULTS
# ==========================================

def aggregate_results(results):

    distribution = Counter()

    for result in results:

        distribution.update(
            result["effect_status_distribution"]
        )

    total_frames = sum(
        result["total_frames"]
        for result in results
    )

    valid_frames = sum(
        result["valid_geometry_frames"]
        for result in results
    )

    complete_masks = sum(
        result["complete_mask_evidence_frames"]
        for result in results
    )

    return {
        "experiments": len(results),

        "passed_experiments": sum(
            result["passed"]
            for result in results
        ),

        "total_frame_instances":
            total_frames,

        "valid_geometry_frames":
            valid_frames,

        "complete_mask_evidence_frames":
            complete_masks,

        "mask_evidence_coverage_percent": (
            100 * complete_masks / valid_frames

            if valid_frames

            else None
        ),

        "conditionally_planned_frames":
            distribution["conditionally_planned"],

        "insufficient_mask_frames":
            distribution["insufficient_mask_evidence"],

        "layout_conflict_frames":
            distribution["layout_effect_conflict"],

        "effect_status_distribution":
            dict(distribution),

        "total_validation_checks": sum(
            result["validation"]["total_checks"]
            for result in results
        ),

        "passed_validation_checks": sum(
            result["validation"]["passed_checks"]
            for result in results
        )
    }


# ==========================================
# 11. MAIN BENCHMARK
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 65)
    print("SEGMENTATION-BASED EFFECTS PLANNING")
    print("=" * 65)

    tests = run_offline_tests()

    if not all(tests.values()):
        raise RuntimeError(
            "Offline segmentation effect tests failed."
        )

    metadata = json.loads(
        METADATA_PATH.read_text(
            encoding="utf-8-sig"
        )
    )

    source = json.loads(
        TRAJECTORY_PATH.read_text(
            encoding="utf-8-sig"
        )
    )

    blur = json.loads(
        BLUR_PATH.read_text(
            encoding="utf-8-sig"
        )
    )

    if source["phase"] != "9.7.6.4":
        raise ValueError(
            "Unexpected trajectory phase."
        )

    if blur["phase"] != "9.7.7.2":
        raise ValueError(
            "Unexpected blur planning phase."
        )

    if not blur["summary"][
        "background_blur_planning_passed"
    ]:
        raise ValueError(
            "Upstream blur benchmark failed."
        )

    trajectories = index_results(
        source["trajectories"]
    )

    blur_results = index_results(
        blur["blur_results"]
    )

    if not trajectories:
        raise ValueError(
            "No trajectories available."
        )

    if trajectories.keys() != blur_results.keys():
        raise ValueError(
            "Upstream experiment mismatch."
        )

    evidence_index = SegmentationEvidenceIndex(
        metadata
    )

    print("\nSEGMENTATION EVIDENCE")

    print(
        "Total records:",
        evidence_index.total_records
    )

    print(
        "Recognized available masks:",
        evidence_index.recognized_records
    )

    print(
        "Status distribution:",
        dict(evidence_index.status_distribution)
    )

    # Prevent an unsupported metadata schema
    # from silently producing an empty benchmark.
    if evidence_index.recognized_records == 0:

        raise ValueError(
            "No recognized mask availability records. "
            "Inspect segmentation frame fields and "
            "status distribution before proceeding."
        )

    planner = SegmentationEffectsPlanner(
        evidence_index
    )

    results = []

    for effect in EFFECTS:

        for key, trajectory in trajectories.items():

            result = planner.plan_trajectory(
                trajectory,
                blur_results[key],
                effect
            )

            results.append(result)

            print(
                f"Scene {result['scene_id']} | "
                f"{result['aspect_ratio']} | "
                f"{result['planning_mode']} | "
                f"Effect: {effect} | "
                f"Planned: "
                f"{result['conditionally_planned_frames']} | "
                f"{'PASS' if result['passed'] else 'FAIL'}"
            )

    effect_summaries = {
        effect: aggregate_results([
            result

            for result in results

            if result["requested_effect"] == effect
        ])

        for effect in EFFECTS
    }

    mode_summaries = {}

    for mode in sorted({
        result["planning_mode"]
        for result in results
    }):

        mode_summaries[mode] = aggregate_results([
            result

            for result in results

            if result["planning_mode"] == mode
        ])

    passed = all(
        result["passed"]
        for result in results
    )

    summary = {
        "offline_tests": len(tests),

        "passed_offline_tests":
            sum(tests.values()),

        "source_trajectories":
            len(trajectories),

        "effect_configurations":
            len(EFFECTS),

        **aggregate_results(results),

        "segmentation_metadata_records":
            evidence_index.total_records,

        "recognized_available_mask_records":
            evidence_index.recognized_records,

        "segmentation_status_distribution":
            dict(evidence_index.status_distribution),

        "average_processing_ms": (
            1000 * sum(
                result["processing_seconds"]
                for result in results
            ) / len(results)
        ),

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "mask_files_verified": False,

        "camera_modified": False,

        "rendering_verified": False,

        "segmentation_effects_planning_passed":
            passed,

        "total_benchmark_seconds":
            time.perf_counter() - start
    }

    report = {
        "schema_version": "1.0",

        "phase": "9.7.7.3",

        "configuration": {
            "effects": list(EFFECTS),

            "feather_radius":
                DEFAULT_FEATHER_RADIUS,

            "recognized_success_statuses":
                sorted(SUCCESS_STATUSES)
        },

        "summary": summary,

        "offline_tests": tests,

        "effect_summaries":
            effect_summaries,

        "planning_mode_summaries":
            mode_summaries,

        "segmentation_effect_results":
            results,

        "limitations": [
            "Mask availability is based on metadata.",

            "Actual mask files are not loaded.",

            "Pixel-level mask quality is not verified.",

            "All selected subjects require mask evidence.",

            "Background removal conflicts with existing "
            "opaque fit-with-blur layouts.",

            "Missing evidence preserves the existing layout.",

            "Effect configurations are benchmark scenarios.",

            "Mask feathering is planned, not executed.",

            "No new segmentation inference is performed.",

            "No actual video effects are rendered."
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
    print("SEGMENTATION EFFECTS SUMMARY")
    print("=" * 65)

    print(json.dumps(summary, indent=4))

    print("\nEFFECT COMPARISON")

    print(
        json.dumps(
            effect_summaries,
            indent=4
        )
    )

    print(f"\nReport saved: {REPORT_PATH}")

    if not passed:
        raise SystemExit(1)

    return report


if __name__ == "__main__":

    main()