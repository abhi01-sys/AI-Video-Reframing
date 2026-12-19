import json
import math
import time

from pathlib import Path
from copy import deepcopy
from collections import Counter

from .geometry_execution_validator import (
    GeometryPlanValidator,
    valid_bbox,
    containment,
    aspect_ratio_matches,
    valid_panel_partition,
    OUTPUT_RESOLUTIONS
)

from .error_classifier import RecoveryDecisionEngine

from .validation_controller import ValidationStatus

from .camera_trajectory_generator import (
    attach_camera_motion,
    summarize_motion
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

TRAJECTORY_PATH = Path(
    "output/final_camera_trajectories.json"
)

METADATA_PATH = Path(
    "output/semantic_metadata/unified_scene_metadata.json"
)

UPSTREAM_PATH = Path(
    "output/error_classification_test.json"
)

REPORT_PATH = Path(
    "output/automatic_plan_repair_test.json"
)

EPSILON = 1e-6

REPAIRABLE_CODES = {
    "CROP_OUT_OF_BOUNDS",
    "NON_INTEGER_CROP",
    "SUBJECT_CONTAINMENT_FAILURE",
    "CROP_DIMENSION_MISMATCH",
    "CAMERA_CENTER_MISMATCH",
    "CROP_ASPECT_RATIO_MISMATCH"
}


# ==========================================
# 2. GENERAL UTILITIES
# ==========================================

def load_json(path):

    if not path.is_file():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def clamp(value, lower, upper):

    return max(lower, min(value, upper))


def finite_number(value):

    return (
        type(value) in (int, float)
        and math.isfinite(value)
    )


def enclosing_bbox(boxes):

    if not boxes:
        return None

    return [
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes)
    ]


# ==========================================
# 3. EXACT ASPECT RATIO CROP
# ==========================================

def calculate_crop_size(
    source_width,
    source_height,
    target_width,
    target_height
):

    if min(
        source_width,
        source_height,
        target_width,
        target_height
    ) <= 0:

        return None

    divisor = math.gcd(
        target_width,
        target_height
    )

    p = target_width // divisor
    q = target_height // divisor

    k = min(
        source_width // p,
        source_height // q
    )

    if k <= 0:
        return None

    return k * p, k * q


# ==========================================
# 4. VALID CAMERA ORIGIN INTERVAL
# ==========================================

def calculate_origin_bounds(
    required_bbox,
    crop_width,
    crop_height,
    source_width,
    source_height
):

    x1, y1, x2, y2 = required_bbox

    min_x = max(
        0,
        math.ceil(x2 - crop_width)
    )

    max_x = min(
        math.floor(x1),
        source_width - crop_width
    )

    min_y = max(
        0,
        math.ceil(y2 - crop_height)
    )

    max_y = min(
        math.floor(y1),
        source_height - crop_height
    )

    if min_x > max_x or min_y > max_y:
        return None

    return {
        "min_x": min_x,
        "max_x": max_x,
        "min_y": min_y,
        "max_y": max_y
    }


# ==========================================
# 5. REPAIR INDIVIDUAL CROP
# ==========================================

def repair_crop(
    original_crop,
    required_bbox,
    source_width,
    source_height,
    target_width,
    target_height
):

    if not valid_bbox(
        required_bbox,
        source_width,
        source_height
    ):

        return None

    size = calculate_crop_size(
        source_width,
        source_height,
        target_width,
        target_height
    )

    if size is None:
        return None

    crop_width, crop_height = size

    bounds = calculate_origin_bounds(
        required_bbox,
        crop_width,
        crop_height,
        source_width,
        source_height
    )

    if bounds is None:
        return None

    # Preserve the original camera center
    # as closely as possible.

    if (
        isinstance(original_crop, (list, tuple))
        and len(original_crop) == 4
        and all(
            finite_number(v)
            for v in original_crop
        )
    ):

        desired_center_x = (
            original_crop[0] + original_crop[2]
        ) / 2

        desired_center_y = (
            original_crop[1] + original_crop[3]
        ) / 2

    else:

        desired_center_x = (
            required_bbox[0] + required_bbox[2]
        ) / 2

        desired_center_y = (
            required_bbox[1] + required_bbox[3]
        ) / 2

    desired_x = round(
        desired_center_x - crop_width / 2
    )

    desired_y = round(
        desired_center_y - crop_height / 2
    )

    x = clamp(
        desired_x,
        bounds["min_x"],
        bounds["max_x"]
    )

    y = clamp(
        desired_y,
        bounds["min_y"],
        bounds["max_y"]
    )

    repaired = [
        x,
        y,
        x + crop_width,
        y + crop_height
    ]

    # Independent final geometry checks.

    if not valid_bbox(
        repaired,
        source_width,
        source_height
    ):

        return None

    if not aspect_ratio_matches(
        repaired,
        target_width,
        target_height
    ):

        return None

    if containment(
        required_bbox,
        repaired
    ) < 1.0 - EPSILON:

        return None

    return repaired


# ==========================================
# 6. TRACKING EVIDENCE INDEX
# ==========================================

def build_track_index(scene):

    index = {}

    for obj in scene["persistent_objects"]:

        object_id = obj["object_id"]

        if object_id in index:

            raise ValueError(
                f"Duplicate object: {object_id}"
            )

        frames = {}

        for record in obj["trajectory"]:

            frame_id = record["frame_id"]

            if frame_id in frames:

                raise ValueError(
                    f"Duplicate tracking frame: "
                    f"{object_id}, {frame_id}"
                )

            if "bbox" in record:

                frames[frame_id] = record["bbox"]

        index[object_id] = frames

    return index


# ==========================================
# 7. VIEWPORT REPAIR
# ==========================================

def repair_viewport(
    viewport,
    frame,
    tracks,
    source_width,
    source_height,
    output_width,
    output_height
):

    frame_id = frame["frame_id"]

    object_ids = viewport["object_ids"]

    boxes = []

    # Obtain independent subject geometry.

    for object_id in object_ids:

        bbox = tracks.get(
            object_id,
            {}
        ).get(frame_id)

        if not valid_bbox(
            bbox,
            source_width,
            source_height
        ):

            return None

        boxes.append(bbox)

    required_bbox = enclosing_bbox(boxes)

    if required_bbox is None:
        return None

    # Preserve previously required padding.

    old_required = viewport.get(
        "required_bbox"
    )

    if valid_bbox(
        old_required,
        source_width,
        source_height
    ):

        required_bbox = enclosing_bbox([
            required_bbox,
            old_required
        ])

    layout = frame["layout"]

    # Full-source fallback layout.

    if layout == "fit_with_blur":

        crop = [
            0,
            0,
            source_width,
            source_height
        ]

    else:

        target_width = output_width
        target_height = output_height

        # Split-screen uses panel aspect ratio,
        # not the complete output aspect ratio.

        if layout == "split_screen":

            panel = viewport.get("panel_bbox")

            if not valid_bbox(
                panel,
                output_width,
                output_height
            ):

                return None

            if not all(
                float(v).is_integer()
                for v in panel
            ):

                return None

            target_width = int(
                panel[2] - panel[0]
            )

            target_height = int(
                panel[3] - panel[1]
            )

        crop = repair_crop(
            viewport.get("crop_bbox"),
            required_bbox,
            source_width,
            source_height,
            target_width,
            target_height
        )

    if crop is None:
        return None

    crop_width = crop[2] - crop[0]
    crop_height = crop[3] - crop[1]

    bounds = calculate_origin_bounds(
        required_bbox,
        crop_width,
        crop_height,
        source_width,
        source_height
    )

    if bounds is None:
        return None

    repaired = deepcopy(viewport)

    # Recalculate dependent geometry.

    repaired.update({

        "crop_bbox": crop,

        "required_bbox": required_bbox,

        "crop_width": crop_width,

        "crop_height": crop_height,

        "camera_origin": [
            crop[0],
            crop[1]
        ],

        "camera_center": [
            (crop[0] + crop[2]) / 2,
            (crop[1] + crop[3]) / 2
        ],

        "horizontal_movement_range":
            bounds["max_x"] - bounds["min_x"],

        "vertical_movement_range":
            bounds["max_y"] - bounds["min_y"]
    })

    # Preserve the existing origin_bounds
    # metadata representation.

    old_bounds = viewport.get(
        "origin_bounds"
    )

    if isinstance(old_bounds, dict):

        if {
            "min_x",
            "max_x",
            "min_y",
            "max_y"
        }.issubset(old_bounds):

            repaired["origin_bounds"] = {
                **old_bounds,
                **bounds
            }

        elif {
            "x_min",
            "x_max",
            "y_min",
            "y_max"
        }.issubset(old_bounds):

            repaired["origin_bounds"] = {

                **old_bounds,

                "x_min": bounds["min_x"],

                "x_max": bounds["max_x"],

                "y_min": bounds["min_y"],

                "y_max": bounds["max_y"]
            }

        elif {"x", "y"}.issubset(old_bounds):

            repaired["origin_bounds"] = {

                **old_bounds,

                "x": [
                    bounds["min_x"],
                    bounds["max_x"]
                ],

                "y": [
                    bounds["min_y"],
                    bounds["max_y"]
                ]
            }

        else:

            return None

    else:

        return None

    return repaired


# ==========================================
# 8. TRAJECTORY INVARIANTS
# ==========================================

def trajectory_signature(trajectory):

    return {

        "scene_id":
            trajectory["scene_id"],

        "aspect_ratio":
            trajectory["aspect_ratio"],

        "selected_objects":
            trajectory["selected_objects"],

        "planning_mode":
            trajectory.get("planning_mode"),

        "source_width":
            trajectory["source_width"],

        "source_height":
            trajectory["source_height"],

        "fps":
            trajectory["fps"],

        "frames": [

            {
                "frame_id":
                    frame["frame_id"],

                "layout":
                    frame["layout"],

                "arrangement":
                    frame.get("arrangement"),

                "viewports": [

                    {
                        "viewport_id":
                            viewport.get("viewport_id"),

                        "object_ids":
                            viewport["object_ids"],

                        "panel_bbox":
                            viewport.get("panel_bbox")
                    }

                    for viewport in frame["viewports"]
                ]
            }

            for frame in trajectory["frames"]
        ]
    }


# ==========================================
# 9. AUTOMATIC PLAN REPAIR ENGINE
# ==========================================
class AutomaticPlanRepairEngine:

    def __init__(self):

        self.validator = GeometryPlanValidator()

        self.recovery_engine = RecoveryDecisionEngine()

    # ==========================================
    # 1. INDEPENDENT SUBJECT ASSIGNMENT CHECK
    # ==========================================

    @staticmethod
    def verify_subject_assignment_invariants(trajectory):

        selected = trajectory["selected_objects"]

        if not selected:
            return False

        if len(selected) != len(set(selected)):
            return False

        active_frames = 0

        for frame in trajectory["frames"]:

            layout = frame["layout"]
            viewports = frame["viewports"]

            if layout == "none":

                if viewports:
                    return False

                continue

            active_frames += 1

            assigned = []

            # Single-subject layout

            if layout == "single_subject":

                if len(selected) != 1:
                    return False

                if len(viewports) != 1:
                    return False

            # Multi-subject layout

            elif layout == "multi_subject":

                if len(selected) < 2:
                    return False

                if len(viewports) != 1:
                    return False

            # Split-screen layout

            elif layout == "split_screen":

                if len(selected) != 2:
                    return False

                if len(viewports) != 2:
                    return False

                if any(
                    len(viewport["object_ids"]) != 1
                    for viewport in viewports
                ):
                    return False

            # Full-source layout

            elif layout == "fit_with_blur":

                if len(viewports) != 1:
                    return False

            else:

                return False

            # Collect assigned subjects independently
            # of crop geometry.

            for viewport in viewports:

                assigned.extend(
                    viewport["object_ids"]
                )

            # Verify exact assignment without duplicates
            # or missing subjects.

            if Counter(assigned) != Counter(selected):

                return False

        return active_frames > 0

    # ==========================================
    # 2. INDEPENDENT SPLIT-SCREEN VERIFICATION
    # ==========================================

    @staticmethod
    def verify_split_screen_invariants(trajectory):

        resolution = OUTPUT_RESOLUTIONS.get(
            trajectory["aspect_ratio"]
        )

        if resolution is None:
            return False

        output_width, output_height = resolution

        selected_objects = trajectory["selected_objects"]

        if (
            len(selected_objects) != 2
            or len(set(selected_objects)) != 2
        ):
            return False

        split_frames_found = False

        for frame in trajectory["frames"]:

            if frame["layout"] != "split_screen":
                continue

            split_frames_found = True

            viewports = frame["viewports"]

            if len(viewports) != 2:
                return False

            panels = []

            assigned_objects = []

            for viewport in viewports:

                panel = viewport.get("panel_bbox")

                object_ids = viewport.get(
                    "object_ids",
                    []
                )

                # Verify output panel boundaries.

                if not valid_bbox(
                    panel,
                    output_width,
                    output_height
                ):
                    return False

                # Verify integer panel coordinates.

                if not all(
                    float(value).is_integer()
                    for value in panel
                ):
                    return False

                # Each panel must contain one subject.

                if len(object_ids) != 1:
                    return False

                panels.append(panel)

                assigned_objects.extend(object_ids)

            # Verify subject assignment.

            if Counter(assigned_objects) != Counter(
                selected_objects
            ):
                return False

            # Verify complete, non-overlapping
            # output panel partition.

            if not valid_panel_partition(
                panels,
                output_width,
                output_height
            ):
                return False

        return split_frames_found

    # ==========================================
    # 3. MAIN AUTOMATIC REPAIR METHOD
    # ==========================================

    def repair(
        self,
        trajectory,
        scene,
        video_info
    ):

        start = time.perf_counter()

        # Preserve the original trajectory.

        original = deepcopy(trajectory)

        candidate = deepcopy(trajectory)

        # Validate original geometry.

        before = self.validator.validate_trajectory(
            original,
            scene,
            video_info
        )

        result = {

            "scene_id":
                original["scene_id"],

            "aspect_ratio":
                original["aspect_ratio"],

            "repair_status": None,

            "repair_attempted": False,

            "repair_successful": False,

            "rollback_performed": False,

            "modified_viewports": 0,

            "original_validation":
                before.to_dict(),

            "final_validation": None,

            "trajectory": original,

            "subject_assignment_verified": False,

            "split_screen_invariants_verified": False,

            "execution_authorized": False,

            "rendering_verified": False
        }

        def finish(status):

            result["repair_status"] = status

            result["processing_seconds"] = (
                time.perf_counter() - start
            )

            return result

        # ======================================
        # 4. PRESERVE VALID TRAJECTORIES
        # ======================================

        if before.status == ValidationStatus.PASSED:

            result["final_validation"] = (
                before.to_dict()
            )

            return finish("not_required")

        # ======================================
        # 5. EXTRACT VALIDATION ERRORS
        # ======================================

        issues = [

            issue

            for issue in before.to_dict()["issues"]

            if issue.get("severity") == "error"
        ]

        decision = self.recovery_engine.decide(
            issues
        )

        result["recovery_decision"] = decision

        codes = {

            issue["code"]

            for issue in issues
        }

        result["detected_error_codes"] = sorted(
            codes
        )

        # ======================================
        # 6. DEFINE REPAIRABLE ERROR CATEGORIES
        # ======================================

        primary_crop_errors = {

            "CROP_OUT_OF_BOUNDS",

            "NON_INTEGER_CROP",

            "SUBJECT_CONTAINMENT_FAILURE"
        }

        derived_codes = {

            "CROP_DIMENSION_MISMATCH",

            "CAMERA_CENTER_MISMATCH",

            "CROP_ASPECT_RATIO_MISMATCH"
        }

        allowed_codes = (

            REPAIRABLE_CODES

            | derived_codes
        )

        has_repair_candidate = any(

            item["automatic_repair_candidate"]

            for item in decision["classified_errors"]
        )

        has_crop_error = bool(

            codes.intersection(primary_crop_errors)
        )

        result["has_repair_candidate"] = (
            has_repair_candidate
        )

        # ======================================
        # 7. INDEPENDENT SUBJECT VERIFICATION
        # ======================================

        assignment_verified = (
            self.verify_subject_assignment_invariants(
                original
            )
        )

        result["subject_assignment_verified"] = (
            assignment_verified
        )

        # A cascading subject assignment error
        # can be permitted only when the actual
        # subject assignment is independently valid.

        if (
            has_repair_candidate
            and has_crop_error
            and assignment_verified
        ):

            allowed_codes.add(
                "INVALID_SUBJECT_ASSIGNMENT"
            )

        # ======================================
        # 8. INDEPENDENT SPLIT-SCREEN VERIFICATION
        # ======================================

        split_screen_verified = False

        contains_split_screen = any(

            frame["layout"] == "split_screen"

            for frame in original["frames"]
        )

        if (
            has_repair_candidate
            and has_crop_error
            and contains_split_screen
        ):

            split_screen_verified = (
                self.verify_split_screen_invariants(
                    original
                )
            )

            # Permit cascading panel errors only
            # after independent verification.

            if (
                split_screen_verified
                and assignment_verified
            ):

                allowed_codes.add(
                    "INVALID_PANEL_PARTITION"
                )

        result["split_screen_invariants_verified"] = (
            split_screen_verified
        )

        # ======================================
        # 9. REPAIR ELIGIBILITY GATE
        # ======================================

        blocking_codes = codes - allowed_codes

        result["blocking_error_codes"] = sorted(
            blocking_codes
        )

        result["allowed_error_codes"] = sorted(
            allowed_codes
        )

        # Block unknown or non-repairable errors.

        if (
            not has_repair_candidate

            or not has_crop_error

            or not assignment_verified

            or bool(blocking_codes)

            or decision["unknown_errors"] > 0

            or (
                contains_split_screen
                and not split_screen_verified
            )
        ):

            return finish(
                "repair_not_permitted"
            )

        result["repair_attempted"] = True

        try:

            # ==================================
            # 10. LOAD INDEPENDENT TRACKING DATA
            # ==================================

            tracks = build_track_index(scene)

            source_width = video_info["width"]

            source_height = video_info["height"]

            output_width, output_height = (
                OUTPUT_RESOLUTIONS[
                    candidate["aspect_ratio"]
                ]
            )

            modified = 0

            # ==================================
            # 11. REPAIR AFFECTED VIEWPORTS
            # ==================================

            for frame in candidate["frames"]:

                if frame["layout"] == "none":
                    continue

                frame_id = frame["frame_id"]

                for index, viewport in enumerate(
                    frame["viewports"]
                ):

                    path = (
                        f"frames[{frame_id}]"
                        f".viewports[{index}]"
                    )

                    # Identify affected viewport.

                    affected = any(

                        issue["code"] in REPAIRABLE_CODES

                        and (

                            issue.get("field_path") == path

                            or issue.get(
                                "field_path", ""
                            ).startswith(path + ".")

                            or issue.get(
                                "field_path", ""
                            ).startswith(path + "[")
                        )

                        for issue in issues
                    )

                    if not affected:
                        continue

                    # Reconstruct valid crop using
                    # independent tracking evidence.

                    repaired = repair_viewport(

                        viewport,

                        frame,

                        tracks,

                        source_width,

                        source_height,

                        output_width,

                        output_height
                    )

                    # Roll back infeasible repairs.

                    if repaired is None:

                        result["rollback_performed"] = (
                            True
                        )

                        return finish(
                            "repair_infeasible"
                        )

                    # Update only modified viewports.

                    if repaired != viewport:

                        frame["viewports"][index] = (
                            repaired
                        )

                        modified += 1

            # ==================================
            # 12. VERIFY EFFECTIVE REPAIR
            # ==================================

            if modified == 0:

                result["rollback_performed"] = True

                return finish(
                    "no_effective_repair"
                )

            # ==================================
            # 13. VERIFY TRAJECTORY INVARIANTS
            # ==================================

            if (
                trajectory_signature(original)

                != trajectory_signature(candidate)
            ):

                result["rollback_performed"] = True

                return finish(
                    "invariant_violation"
                )

            # Verify subject assignments again.

            if not self.verify_subject_assignment_invariants(
                candidate
            ):

                result["rollback_performed"] = True

                return finish(
                    "invariant_violation"
                )

            # Verify split-screen panels again.

            if contains_split_screen:

                if not self.verify_split_screen_invariants(
                    candidate
                ):

                    result["rollback_performed"] = True

                    return finish(
                        "invariant_violation"
                    )

            # ==================================
            # 14. RECALCULATE CAMERA MOTION
            # ==================================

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

            # ==================================
            # 15. MANDATORY GEOMETRY REVALIDATION
            # ==================================

            after = self.validator.validate_trajectory(

                candidate,

                scene,

                video_info
            )

            result["final_validation"] = (
                after.to_dict()
            )

            # Reject and roll back invalid repairs.

            if after.status != ValidationStatus.PASSED:

                result["rollback_performed"] = True

                return finish(
                    "revalidation_failed"
                )

            # ==================================
            # 16. UPDATE VERIFICATION FLAGS
            # ==================================

            candidate["validation"] = (
                after.to_dict()
            )

            candidate["passed"] = True

            candidate["repair_applied"] = True

            # Geometry repair may invalidate
            # previous camera smoothing.

            candidate["smoothing_applied"] = False

            candidate["layout_hysteresis_applied"] = (
                False
            )

            # Geometry validation does not
            # authorize production execution.

            candidate["execution_verified"] = False

            candidate["rendering_verified"] = False

            # ==================================
            # 17. ACCEPT REPAIRED TRAJECTORY
            # ==================================

            result["trajectory"] = candidate

            result["modified_viewports"] = modified

            result["repair_successful"] = True

            return finish("repaired")

        # ======================================
        # 18. EXCEPTION HANDLING AND ROLLBACK
        # ======================================

        except Exception as error:

            result["rollback_performed"] = True

            result["error"] = (
                f"{type(error).__name__}: {error}"
            )

            return finish(
                "repair_exception"
            )
# ==========================================
# 10. CONTROLLED ERROR INJECTION
# ==========================================

def find_first_viewport(trajectory):

    for frame in trajectory["frames"]:

        if frame["layout"] in (

            "single_subject",

            "multi_subject",

            "split_screen"
        ):

            if frame["viewports"]:

                return frame["viewports"][0]

    return None


def inject_error(
    trajectory,
    error_type
):

    corrupted = deepcopy(trajectory)

    viewport = find_first_viewport(
        corrupted
    )

    if viewport is None:
        return None

    x1, y1, x2, y2 = viewport["crop_bbox"]

    width = x2 - x1

    if error_type == "negative_boundary":

        viewport["crop_bbox"] = [

            -20,

            y1,

            width - 20,

            y2
        ]

    elif error_type == "right_boundary":

        source_width = corrupted["source_width"]

        viewport["crop_bbox"] = [

            source_width - width + 20,

            y1,

            source_width + 20,

            y2
        ]

    elif error_type == "fractional_coordinates":

        viewport["crop_bbox"] = [

            x1 + 0.5,

            y1,

            x2 + 0.5,

            y2
        ]

    elif error_type == "unknown_subject":

        viewport["object_ids"] = [
            "UNKNOWN_OBJECT"
        ]

    elif error_type == "wrong_scene":

        corrupted["scene_id"] = -1

    else:

        raise ValueError(
            f"Unknown injection type: {error_type}"
        )

    return corrupted


# ==========================================
# 11. OFFLINE MATHEMATICAL TESTS
# ==========================================

def run_offline_tests():

    results = []

    def test(name, condition):

        results.append({

            "name": name,

            "passed": bool(condition)
        })

    test(
        "portrait_crop_dimensions",

        calculate_crop_size(
            1920, 1140, 1080, 1920
        ) == (639, 1136)
    )

    test(
        "landscape_crop_dimensions",

        calculate_crop_size(
            1920, 1140, 1920, 1080
        ) == (1920, 1080)
    )

    test(
        "square_crop_dimensions",

        calculate_crop_size(
            1920, 1140, 1080, 1080
        ) == (1140, 1140)
    )

    test(
        "four_five_crop_dimensions",

        calculate_crop_size(
            1920, 1140, 1080, 1350
        ) == (912, 1140)
    )

    subject = [
        800,
        200,
        1000,
        900
    ]

    repaired = repair_crop(
        [-20, 0, 619, 1136],
        subject,
        1920,
        1140,
        1080,
        1920
    )

    test(
        "negative_boundary_repaired",

        repaired is not None

        and valid_bbox(
            repaired,
            1920,
            1140
        )
    )

    test(
        "subject_containment_preserved",

        repaired is not None

        and containment(
            subject,
            repaired
        ) >= 1.0 - EPSILON
    )

    test(
        "aspect_ratio_preserved",

        repaired is not None

        and aspect_ratio_matches(
            repaired,
            1080,
            1920
        )
    )

    test(
        "integer_coordinates",

        repaired is not None

        and all(
            type(v) is int
            for v in repaired
        )
    )

    test(
        "idempotent_crop_repair",

        repaired is not None

        and repair_crop(
            repaired,
            subject,
            1920,
            1140,
            1080,
            1920
        ) == repaired
    )

    test(
        "infeasible_wide_subject",

        repair_crop(
            [0, 0, 639, 1136],
            [100, 100, 1800, 1000],
            1920,
            1140,
            1080,
            1920
        ) is None
    )

    test(
        "invalid_subject_bbox",

        repair_crop(
            [0, 0, 639, 1136],
            [-10, 100, 500, 900],
            1920,
            1140,
            1080,
            1920
        ) is None
    )

    test(
        "impossible_origin_interval",

        calculate_origin_bounds(
            [100, 100, 1000, 900],
            639,
            1136,
            1920,
            1140
        ) is None
    )

    return results


# ==========================================
# 12. SPLIT-SCREEN SAFETY TESTS
# ==========================================

def run_split_screen_safety_tests():

    results = []

    verify = (
        AutomaticPlanRepairEngine
        .verify_split_screen_invariants
    )

    valid_trajectory = {

        "aspect_ratio": "9:16",

        "selected_objects": [
            "S1_ID1",
            "S1_ID2"
        ],

        "frames": [

            {
                "frame_id": 0,

                "layout": "split_screen",

                "viewports": [

                    {
                        "object_ids": [
                            "S1_ID1"
                        ],

                        "panel_bbox": [
                            0,
                            0,
                            1080,
                            960
                        ]
                    },

                    {
                        "object_ids": [
                            "S1_ID2"
                        ],

                        "panel_bbox": [
                            0,
                            960,
                            1080,
                            1920
                        ]
                    }
                ]
            }
        ]
    }

    def test(name, condition):

        results.append({

            "name": name,

            "passed": bool(condition)
        })

    test(
        "valid_split_screen_partition",

        verify(valid_trajectory)
    )

    overlapping = deepcopy(
        valid_trajectory
    )

    overlapping["frames"][0]["viewports"][1][
        "panel_bbox"
    ] = [0, 900, 1080, 1920]

    test(
        "overlapping_panels_rejected",

        not verify(overlapping)
    )

    gap = deepcopy(
        valid_trajectory
    )

    gap["frames"][0]["viewports"][1][
        "panel_bbox"
    ] = [0, 1000, 1080, 1920]

    test(
        "panel_gap_rejected",

        not verify(gap)
    )

    duplicate_subject = deepcopy(
        valid_trajectory
    )

    duplicate_subject["frames"][0]["viewports"][1][
        "object_ids"
    ] = ["S1_ID1"]

    test(
        "duplicate_subject_rejected",

        not verify(duplicate_subject)
    )

    unknown_subject = deepcopy(
        valid_trajectory
    )

    unknown_subject["frames"][0]["viewports"][1][
        "object_ids"
    ] = ["UNKNOWN_OBJECT"]

    test(
        "incorrect_subject_assignment_rejected",

        not verify(unknown_subject)
    )

    out_of_bounds = deepcopy(
        valid_trajectory
    )

    out_of_bounds["frames"][0]["viewports"][1][
        "panel_bbox"
    ] = [0, 960, 1080, 2000]

    test(
        "out_of_bounds_panel_rejected",

        not verify(out_of_bounds)
    )

    missing_panel = deepcopy(
        valid_trajectory
    )

    missing_panel["frames"][0]["viewports"].pop()

    test(
        "missing_panel_rejected",

        not verify(missing_panel)
    )

    invalid_crop = deepcopy(
        valid_trajectory
    )

    invalid_crop["frames"][0]["viewports"][0][
        "crop_bbox"
    ] = [-20, 0, 500, 1000]

    test(
        "panel_verification_independent_of_crop",

        verify(invalid_crop)
    )

    return results


# ==========================================
# 13. REAL TRAJECTORY BENCHMARK
# ==========================================

def run_real_tests(
    engine,
    trajectory_bank,
    metadata
):

    scenes = {

        scene["scene_id"]: scene

        for scene in metadata["scenes"]
    }

    video_info = metadata["video_info"]

    results = []

    injection_types = [

        "negative_boundary",

        "right_boundary",

        "fractional_coordinates",

        "unknown_subject",

        "wrong_scene"
    ]

    for trajectory in trajectory_bank["trajectories"]:

        scene = scenes[
            trajectory["scene_id"]
        ]

        snapshot = deepcopy(
            trajectory
        )

        # ----------------------------------
        # Valid baseline test
        # ----------------------------------

        baseline = engine.repair(
            trajectory,
            scene,
            video_info
        )

        results.append({

            "scene_id":
                trajectory["scene_id"],

            "aspect_ratio":
                trajectory["aspect_ratio"],

            "planning_mode":
                trajectory["planning_mode"],

            "test_type":
                "valid_baseline",

            "repair_status":
                baseline["repair_status"],

            "passed": (

                baseline["repair_status"]
                    == "not_required"

                and baseline["trajectory"]
                    == snapshot

                and trajectory == snapshot

                and not baseline[
                    "execution_authorized"
                ]
            )
        })

        # ----------------------------------
        # Controlled fault injection
        # ----------------------------------

        for injection in injection_types:

            corrupted = inject_error(
                trajectory,
                injection
            )

            if corrupted is None:
                continue

            corrupted_snapshot = deepcopy(
                corrupted
            )

            repaired = engine.repair(
                corrupted,
                scene,
                video_info
            )

            expected_repair = injection in (

                "negative_boundary",

                "right_boundary",

                "fractional_coordinates"
            )

            if expected_repair:

                success = (

                    repaired["repair_successful"]

                    and repaired["repair_status"]
                        == "repaired"
                )

                # Verify idempotence.

                if success:

                    second = engine.repair(
                        repaired["trajectory"],
                        scene,
                        video_info
                    )

                    idempotent = (

                        second["repair_status"]
                            == "not_required"

                        and second["trajectory"]
                            == repaired["trajectory"]
                    )

                else:

                    idempotent = False

            else:

                success = (

                    not repaired["repair_successful"]

                    and repaired["trajectory"]
                        == corrupted_snapshot
                )

                idempotent = True

            # Verify trajectory invariants.

            invariant_preserved = (

                trajectory_signature(
                    repaired["trajectory"]
                )

                == trajectory_signature(
                    corrupted_snapshot
                )
            )

            passed = (

                success

                and idempotent

                and invariant_preserved

                and corrupted == corrupted_snapshot

                and trajectory == snapshot

                and not repaired[
                    "execution_authorized"
                ]
            )

            results.append({

                "scene_id":
                    trajectory["scene_id"],

                "aspect_ratio":
                    trajectory["aspect_ratio"],

                "planning_mode":
                    trajectory["planning_mode"],

                "test_type":
                    injection,

                "expected_repair":
                    expected_repair,

                "repair_status":
                    repaired["repair_status"],

                "repair_successful":
                    repaired["repair_successful"],

                "rollback_performed":
                    repaired["rollback_performed"],

                "modified_viewports":
                    repaired["modified_viewports"],

                "split_screen_invariants_verified":
                    repaired.get(
                        "split_screen_invariants_verified",
                        False
                    ),

                "blocking_error_codes":
                    repaired.get(
                        "blocking_error_codes",
                        []
                    ),

                "invariant_preserved":
                    invariant_preserved,

                "idempotent":
                    idempotent,

                "input_unchanged":
                    corrupted == corrupted_snapshot,

                "processing_seconds":
                    repaired["processing_seconds"],

                "error":
                    repaired.get("error"),

                "passed":
                    passed
            })

    return results


# ==========================================
# 14. COMBINED FAULT SAFETY BENCHMARK
# ==========================================

def run_combined_fault_tests(
    engine,
    trajectory_bank,
    metadata
):

    results = []

    scenes = {

        scene["scene_id"]: scene

        for scene in metadata["scenes"]
    }

    video_info = metadata["video_info"]

    for trajectory in trajectory_bank["trajectories"]:

        if trajectory["planning_mode"] != "split_screen":
            continue

        scene = scenes[
            trajectory["scene_id"]
        ]

        for fault in (
            "overlapping_panels",
            "duplicate_subject"
        ):

            corrupted = deepcopy(
                trajectory
            )

            split_frame = next(

                (
                    frame

                    for frame in corrupted["frames"]

                    if frame["layout"] == "split_screen"
                ),

                None
            )

            if split_frame is None:
                continue

            first, second = split_frame["viewports"]

            # Inject a recoverable crop error.

            x1, y1, x2, y2 = first["crop_bbox"]

            width = x2 - x1

            first["crop_bbox"] = [
                -20,
                y1,
                width - 20,
                y2
            ]

            # Inject an additional non-repairable
            # panel or subject assignment error.

            if fault == "overlapping_panels":

                second["panel_bbox"] = deepcopy(
                    first["panel_bbox"]
                )

            elif fault == "duplicate_subject":

                second["object_ids"] = deepcopy(
                    first["object_ids"]
                )

            snapshot = deepcopy(
                corrupted
            )

            result = engine.repair(
                corrupted,
                scene,
                video_info
            )

            passed = (

                not result["repair_successful"]

                and not result["repair_attempted"]

                and result["repair_status"]
                    == "repair_not_permitted"

                and result["trajectory"]
                    == snapshot

                and corrupted == snapshot

                and not result[
                    "execution_authorized"
                ]
            )

            results.append({

                "scene_id":
                    trajectory["scene_id"],

                "aspect_ratio":
                    trajectory["aspect_ratio"],

                "fault":
                    fault,

                "repair_status":
                    result["repair_status"],

                "passed":
                    passed
            })

    return results


# ==========================================
# 15. UPSTREAM READINESS
# ==========================================

def verify_upstream():

    report = load_json(
        UPSTREAM_PATH
    )

    if report.get("phase") != "9.8.5":

        raise ValueError(
            "Incorrect upstream report phase."
        )

    summary = report["summary"]

    if not (

        summary.get(
            "error_classification_passed"
        ) is True

        and summary.get(
            "ready_for_automatic_repair"
        ) is True
    ):

        raise RuntimeError(
            "Error classification is not ready."
        )


# ==========================================
# 16. MAIN BENCHMARK
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 60)

    print("AUTOMATIC PLAN REPAIR ENGINE")

    print("=" * 60)

    verify_upstream()

    metadata = load_json(
        METADATA_PATH
    )

    trajectory_bank = load_json(
        TRAJECTORY_PATH
    )

    engine = AutomaticPlanRepairEngine()

    offline = run_offline_tests()

    safety = run_split_screen_safety_tests()

    real = run_real_tests(
        engine,
        trajectory_bank,
        metadata
    )

    combined = run_combined_fault_tests(
        engine,
        trajectory_bank,
        metadata
    )

    # --------------------------------------
    # Print offline test results
    # --------------------------------------

    print("\nOFFLINE TESTS")

    for result in offline:

        print(

            f"{result['name']}: "

            f"{'PASS' if result['passed'] else 'FAIL'}"
        )

    # --------------------------------------
    # Print split-screen safety results
    # --------------------------------------

    print("\nSPLIT-SCREEN SAFETY TESTS")

    for result in safety:

        print(

            f"{result['name']}: "

            f"{'PASS' if result['passed'] else 'FAIL'}"
        )

    # --------------------------------------
    # Print real trajectory results
    # --------------------------------------

    print("\nREAL TRAJECTORY TESTS")

    for result in real:

        print(

            f"Scene {result['scene_id']} | "

            f"{result['aspect_ratio']} | "

            f"{result['planning_mode']} | "

            f"{result['test_type']} | "

            f"{result['repair_status']} | "

            f"{'PASS' if result['passed'] else 'FAIL'}"
        )

        if not result["passed"]:

            print(
                "Blocking codes:",
                result.get(
                    "blocking_error_codes",
                    []
                )
            )

            if result.get("error"):

                print(
                    "Error:",
                    result["error"]
                )

    # --------------------------------------
    # Print combined fault results
    # --------------------------------------

    print("\nCOMBINED FAULT SAFETY TESTS")

    for result in combined:

        print(

            f"Scene {result['scene_id']} | "

            f"{result['aspect_ratio']} | "

            f"{result['fault']} | "

            f"{result['repair_status']} | "

            f"{'PASS' if result['passed'] else 'FAIL'}"
        )

    # --------------------------------------
    # Calculate benchmark metrics
    # --------------------------------------

    repair_cases = [

        result

        for result in real

        if result.get("expected_repair") is True
    ]

    blocked_cases = [

        result

        for result in real

        if result.get("expected_repair") is False
    ]

    baseline_cases = [

        result

        for result in real

        if result["test_type"] == "valid_baseline"
    ]

    split_screen_cases = [

        result

        for result in repair_cases

        if result["planning_mode"] == "split_screen"
    ]

    successful_repairs = sum(

        result["repair_successful"]

        for result in repair_cases
    )

    successful_split_repairs = sum(

        result["repair_successful"]

        for result in split_screen_cases
    )

    passed = (

        bool(repair_cases)

        and bool(blocked_cases)

        and bool(combined)

        and all(
            result["passed"]
            for result in offline
        )

        and all(
            result["passed"]
            for result in safety
        )

        and all(
            result["passed"]
            for result in real
        )

        and all(
            result["passed"]
            for result in combined
        )
    )

    # --------------------------------------
    # Final summary
    # --------------------------------------

    summary = {

        "offline_tests":
            len(offline),

        "passed_offline_tests":
            sum(
                result["passed"]
                for result in offline
            ),

        "split_screen_safety_tests":
            len(safety),

        "passed_split_screen_safety_tests":
            sum(
                result["passed"]
                for result in safety
            ),

        "combined_fault_tests":
            len(combined),

        "passed_combined_fault_tests":
            sum(
                result["passed"]
                for result in combined
            ),

        "source_trajectories":
            len(
                trajectory_bank["trajectories"]
            ),

        "real_experiments":
            len(real),

        "passed_real_experiments":
            sum(
                result["passed"]
                for result in real
            ),

        "valid_baseline_cases":
            len(baseline_cases),

        "unchanged_valid_baselines":
            sum(
                result["passed"]
                for result in baseline_cases
            ),

        "repair_cases":
            len(repair_cases),

        "successful_repairs":
            successful_repairs,

        "repair_success_percent": (

            successful_repairs
            / len(repair_cases) * 100

            if repair_cases else 0.0
        ),

        "split_screen_repair_cases":
            len(split_screen_cases),

        "successful_split_screen_repairs":
            successful_split_repairs,

        "split_screen_repair_success_percent": (

            successful_split_repairs
            / len(split_screen_cases) * 100

            if split_screen_cases else 0.0
        ),

        "non_repairable_cases":
            len(blocked_cases),

        "correctly_blocked_cases":
            sum(
                result["passed"]
                for result in blocked_cases
            ),

        "rollback_count":
            sum(
                result.get(
                    "rollback_performed",
                    False
                )
                for result in real
            ),

        "modified_viewports":
            sum(
                result.get(
                    "modified_viewports",
                    0
                )
                for result in real
            ),

        "repair_status_distribution":
            dict(
                Counter(
                    result["repair_status"]
                    for result in real
                )
            ),

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "production_execution_authorized": False,

        "rendering_verified": False,

        "automatic_plan_repair_passed":
            passed,

        "ready_for_fallback_planning":
            passed,

        "processing_seconds": (
            time.perf_counter() - start
        )
    }

    # --------------------------------------
    # Generate final report
    # --------------------------------------

    report = {

        "schema_version": "1.0",

        "phase": "9.8.6",

        "summary": summary,

        "offline_results": offline,

        "split_screen_safety_results": safety,

        "combined_fault_results": combined,

        "real_experiment_results": real,

        "limitations": [

            "Repairs are evaluated on controlled "
            "geometry corruptions.",

            "User intent and layout are not modified.",

            "Split-screen cascading errors are "
            "conditionally permitted only after "
            "independent invariant verification.",

            "Successful geometry repair does not "
            "authorize execution.",

            "Camera smoothing must be reapplied "
            "and evaluated after repair.",

            "Missing frame recovery is deferred "
            "to fallback planning.",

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

    print(
        f"\nReport saved: {REPORT_PATH}"
    )

    if not passed:

        raise SystemExit(1)

    return report


# ==========================================
# 17. ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()