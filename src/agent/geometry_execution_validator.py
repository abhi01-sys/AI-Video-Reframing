import json
import math
import time

from pathlib import Path
from copy import deepcopy
from collections import Counter

from .validation_controller import (
    ValidationStage,
    ValidationStatus,
    ValidationIssue,
    StageResult,
    Severity
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

TRAJECTORY_PATH = Path(
    "output/final_camera_trajectories.json"
)

METADATA_PATH = Path(
    "output/semantic_metadata/"
    "unified_scene_metadata.json"
)

UPSTREAM_PATH = Path(
    "output/semantic_plan_validation_test.json"
)

REPORT_PATH = Path(
    "output/geometry_execution_validation_test.json"
)

OUTPUT_RESOLUTIONS = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350)
}

SUPPORTED_LAYOUTS = {
    "single_subject",
    "multi_subject",
    "split_screen",
    "fit_with_blur"
}

EPSILON = 1e-6


# ==========================================
# 2. GENERAL UTILITIES
# ==========================================

def load_json(path):

    if not path.is_file():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def finite_number(value):

    return (
        type(value) in (int, float)
        and math.isfinite(value)
    )


def valid_bbox(bbox, width, height):

    if not isinstance(bbox, (list, tuple)):
        return False

    if len(bbox) != 4:
        return False

    if not all(finite_number(v) for v in bbox):
        return False

    x1, y1, x2, y2 = bbox

    return (
        0 <= x1 < x2 <= width
        and 0 <= y1 < y2 <= height
    )


def bbox_area(bbox):

    x1, y1, x2, y2 = bbox

    return max(0, x2 - x1) * max(0, y2 - y1)


def intersection_area(a, b):

    width = max(
        0,
        min(a[2], b[2]) - max(a[0], b[0])
    )

    height = max(
        0,
        min(a[3], b[3]) - max(a[1], b[1])
    )

    return width * height


def containment(subject, crop):

    area = bbox_area(subject)

    if area <= 0:
        return 0.0

    return intersection_area(
        subject,
        crop
    ) / area


def aspect_ratio_matches(
    crop,
    output_width,
    output_height
):

    width = crop[2] - crop[0]

    height = crop[3] - crop[1]

    return math.isclose(
        width * output_height,
        height * output_width,
        rel_tol=EPSILON,
        abs_tol=EPSILON
    )


def integer_coordinates(bbox):

    return all(
        finite_number(value)
        and float(value).is_integer()
        for value in bbox
    )


# ==========================================
# 3. SPLIT-SCREEN VALIDATION
# ==========================================

def valid_panel_partition(
    panels,
    output_width,
    output_height
):

    if len(panels) != 2:
        return False

    if not all(
        valid_bbox(
            panel,
            output_width,
            output_height
        )
        and integer_coordinates(panel)

        for panel in panels
    ):
        return False

    if intersection_area(
        panels[0],
        panels[1]
    ) > EPSILON:

        return False

    total_area = sum(
        bbox_area(panel)
        for panel in panels
    )

    return math.isclose(
        total_area,
        output_width * output_height,
        rel_tol=0,
        abs_tol=EPSILON
    )


# ==========================================
# 4. STANDARDIZED CHECK COLLECTOR
# ==========================================

class CheckCollector:

    def __init__(self, stage):

        self.stage = stage

        self.issues = []

        self.checks = 0

        self.start = time.perf_counter()

    def check(
        self,
        condition,
        code,
        message,
        path,
        recoverable=False
    ):

        self.checks += 1

        if not condition:

            self.issues.append(
                ValidationIssue(
                    code=code,
                    message=message,
                    stage=self.stage,
                    field_path=path,
                    severity=Severity.ERROR,
                    recoverable=recoverable
                )
            )

        return bool(condition)

    def result(self):

        passed = not self.issues

        return StageResult(
            stage=self.stage,

            status=(
                ValidationStatus.PASSED
                if passed
                else ValidationStatus.FAILED
            ),

            issues=self.issues,

            checks_performed=self.checks,

            processing_seconds=(
                time.perf_counter() - self.start
            ),

            message=(
                f"{self.stage.value} validation "
                f"{'passed' if passed else 'failed'}."
            )
        )


# ==========================================
# 5. GEOMETRY VALIDATOR
# ==========================================

class GeometryPlanValidator:

    def validate_trajectory(
        self,
        trajectory,
        scene,
        video_info
    ):

        checks = CheckCollector(
            ValidationStage.GEOMETRY
        )

        width = video_info["width"]

        height = video_info["height"]

        ratio = trajectory.get("aspect_ratio")

        if not checks.check(
            ratio in OUTPUT_RESOLUTIONS,
            "INVALID_OUTPUT_RATIO",
            "Unsupported output aspect ratio.",
            "aspect_ratio"
        ):

            return checks.result()

        out_w, out_h = OUTPUT_RESOLUTIONS[ratio]

        selected = trajectory["selected_objects"]

        frames = trajectory["frames"]

        start_frame = scene["start_frame"]

        end_frame = scene["end_frame"]

        checks.check(
            trajectory["scene_id"] == scene["scene_id"],
            "GEOMETRY_SCENE_MISMATCH",
            "Trajectory belongs to another scene.",
            "scene_id"
        )

        checks.check(
            trajectory["source_width"] == width
            and trajectory["source_height"] == height,
            "SOURCE_DIMENSION_MISMATCH",
            "Source dimensions differ from metadata.",
            "source_resolution"
        )

        checks.check(
            finite_number(trajectory.get("fps"))
            and trajectory["fps"] > 0
            and math.isclose(
                trajectory["fps"],
                video_info["fps"],
                rel_tol=EPSILON
            ),
            "INVALID_TRAJECTORY_FPS",
            "Trajectory FPS differs from source FPS.",
            "fps"
        )

        expected_frames = list(
            range(start_frame, end_frame)
        )

        actual_frames = [
            frame["frame_id"]
            for frame in frames
        ]

        checks.check(
            actual_frames == expected_frames,
            "INVALID_FRAME_SEQUENCE",
            "Frames are missing, duplicated or unordered.",
            "frames"
        )

        checks.check(
            len(selected) == len(set(selected)),
            "DUPLICATE_SELECTED_SUBJECT",
            "Duplicate subject IDs.",
            "selected_objects"
        )

        # Index independent tracking evidence.

        tracks = {}

        for obj in scene["persistent_objects"]:

            tracks[obj["object_id"]] = {
                record["frame_id"]: record["bbox"]

                for record in obj["trajectory"]

                if "bbox" in record
            }

        checks.check(
            all(obj in tracks for obj in selected),
            "UNKNOWN_GEOMETRY_SUBJECT",
            "Selected subject has no tracking evidence.",
            "selected_objects"
        )

        for frame in frames:

            frame_id = frame["frame_id"]

            path = f"frames[{frame_id}]"

            layout = frame["layout"]

            viewports = frame["viewports"]

            # Missing geometry is recorded, not
            # silently treated as executable.

            if layout == "none":

                checks.check(
                    not viewports,
                    "UNEXPECTED_MISSING_FRAME_VIEWPORT",
                    "Missing geometry must not contain viewports.",
                    path
                )

                continue

            if not checks.check(
                layout in SUPPORTED_LAYOUTS,
                "UNSUPPORTED_GEOMETRY_LAYOUT",
                "Unsupported frame layout.",
                path
            ):

                continue

            expected_count = (
                2 if layout == "split_screen" else 1
            )

            checks.check(
                len(viewports) == expected_count,
                "INVALID_VIEWPORT_COUNT",
                "Unexpected number of viewports.",
                path
            )

            if layout == "single_subject":

                checks.check(
                    len(selected) == 1,
                    "INVALID_SINGLE_SUBJECT_COUNT",
                    "Single-subject layout requires one subject.",
                    path
                )

            if layout == "multi_subject":

                checks.check(
                    len(selected) >= 2,
                    "INVALID_GROUP_SUBJECT_COUNT",
                    "Group layout requires multiple subjects.",
                    path
                )

            if layout == "split_screen":

                checks.check(
                    len(selected) == 2,
                    "INVALID_SPLIT_SUBJECT_COUNT",
                    "Split-screen requires two subjects.",
                    path
                )

            assigned_objects = []

            panels = []

            for index, viewport in enumerate(viewports):

                vp_path = (
                    f"{path}.viewports[{index}]"
                )

                # Validate independent evidence before crop-dependent checks.
                object_ids = viewport.get(
                    "object_ids",
                    []
                )

                assigned_objects.extend(object_ids)

                if layout == "split_screen":

                    checks.check(
                        len(object_ids) == 1,
                        "INVALID_PANEL_ASSIGNMENT",
                        "Each panel requires one subject.",
                        vp_path
                    )

                valid_subjects = []

                for object_id in object_ids:

                    subject = tracks.get(
                        object_id,
                        {}
                    ).get(frame_id)

                    if not checks.check(
                        valid_bbox(
                            subject,
                            width,
                            height
                        ),
                        "MISSING_SUBJECT_GEOMETRY",
                        f"No valid bbox for {object_id}.",
                        vp_path
                    ):

                        continue

                    valid_subjects.append((object_id, subject))

                panel_valid = False
                if layout == "split_screen":
                    panel = viewport.get("panel_bbox")
                    panels.append(panel)
                    panel_valid = checks.check(
                        valid_bbox(panel, out_w, out_h),
                        "INVALID_PANEL_BOUNDARY",
                        "Panel exceeds output dimensions.",
                        vp_path
                    )

                crop = viewport.get("crop_bbox")

                if not checks.check(
                    valid_bbox(crop, width, height),
                    "CROP_OUT_OF_BOUNDS",
                    "Invalid source crop coordinates.",
                    vp_path,
                    recoverable=True
                ):

                    continue

                checks.check(
                    integer_coordinates(crop),
                    "NON_INTEGER_CROP",
                    "Crop coordinates must represent pixels.",
                    vp_path,
                    recoverable=True
                )

                crop_w = crop[2] - crop[0]

                crop_h = crop[3] - crop[1]

                checks.check(
                    viewport.get("crop_width") == crop_w
                    and viewport.get("crop_height") == crop_h,
                    "CROP_DIMENSION_MISMATCH",
                    "Stored crop dimensions are inconsistent.",
                    vp_path
                )

                expected_center = [
                    (crop[0] + crop[2]) / 2,
                    (crop[1] + crop[3]) / 2
                ]

                center = viewport.get("camera_center")

                checks.check(
                    isinstance(center, (list, tuple))
                    and len(center) == 2
                    and all(
                        finite_number(a)
                        and math.isclose(
                            a,
                            b,
                            abs_tol=EPSILON
                        )
                        for a, b in zip(
                            center,
                            expected_center
                        )
                    ),
                    "CAMERA_CENTER_MISMATCH",
                    "Camera center differs from crop center.",
                    vp_path
                )

                if layout == "fit_with_blur":

                    checks.check(
                        list(crop) == [
                            0, 0, width, height
                        ],
                        "INVALID_FULL_SOURCE_REGION",
                        "Full-source layout must preserve source.",
                        vp_path
                    )

                elif layout == "split_screen":

                    if panel_valid:

                        panel_w = panel[2] - panel[0]

                        panel_h = panel[3] - panel[1]

                        checks.check(
                            aspect_ratio_matches(
                                crop,
                                panel_w,
                                panel_h
                            ),
                            "PANEL_ASPECT_RATIO_MISMATCH",
                            "Crop does not match panel ratio.",
                            vp_path
                        )

                else:

                    checks.check(
                        aspect_ratio_matches(
                            crop,
                            out_w,
                            out_h
                        ),
                        "CROP_ASPECT_RATIO_MISMATCH",
                        "Crop does not match output ratio.",
                        vp_path
                    )

                for object_id, subject in valid_subjects:

                    checks.check(
                        containment(subject, crop)
                        >= 1.0 - EPSILON,
                        "SUBJECT_CONTAINMENT_FAILURE",
                        f"Crop cuts off {object_id}.",
                        vp_path,
                        recoverable=True
                    )

            checks.check(
                Counter(assigned_objects)
                == Counter(selected),
                "INVALID_SUBJECT_ASSIGNMENT",
                "Subjects are missing or duplicated.",
                path
            )

            if layout == "split_screen":

                checks.check(
                    valid_panel_partition(
                        panels,
                        out_w,
                        out_h
                    ),
                    "INVALID_PANEL_PARTITION",
                    "Panels overlap or leave empty space.",
                    path
                )

        return checks.result()

    def validate(self, plan, context):

        metadata = context.scene_metadata

        checks = CheckCollector(
            ValidationStage.GEOMETRY
        )

        trajectory = metadata.get("trajectory")

        scene = metadata.get("scene")

        video_info = metadata.get("video_info")

        if not checks.check(
            all(
                isinstance(item, dict)

                for item in [
                    trajectory,
                    scene,
                    video_info
                ]
            ),
            "MISSING_GEOMETRY_EVIDENCE",
            "Required trajectory evidence is unavailable.",
            "trajectory"
        ):

            return checks.result()

        checks.check(
            trajectory.get("scene_id")
            == plan["scene_id"],
            "PLAN_TRAJECTORY_SCENE_MISMATCH",
            "Plan and trajectory reference different scenes.",
            "scene_id"
        )

        checks.check(
            trajectory.get("aspect_ratio")
            == plan["aspect_ratio"],
            "PLAN_TRAJECTORY_RATIO_MISMATCH",
            "Plan and trajectory aspect ratios differ.",
            "aspect_ratio"
        )

        checks.check(
            trajectory.get("selected_objects")
            == plan["selected_objects"],
            "PLAN_TRAJECTORY_SUBJECT_MISMATCH",
            "Plan and trajectory subjects differ.",
            "selected_objects"
        )

        for frame in trajectory.get("frames", []):

            layout = frame["layout"]

            checks.check(
                layout == plan["layout"]
                or layout == "none",
                "PLAN_FRAME_LAYOUT_MISMATCH",
                "Frame layout differs from approved plan.",
                f"frames[{frame['frame_id']}]"
            )

        if checks.issues:

            return checks.result()

        result = self.validate_trajectory(
            trajectory,
            scene,
            video_info
        )

        checks.issues.extend(result.issues)

        checks.checks += result.checks_performed

        return checks.result()

    def __call__(self, plan, context):

        return self.validate(plan, context)


# ==========================================
# 6. EXECUTION FEASIBILITY VALIDATOR
# ==========================================

class ExecutionFeasibilityValidator:

    def validate_trajectory(
        self,
        trajectory,
        capabilities,
        background_effect="none"
    ):

        checks = CheckCollector(
            ValidationStage.EXECUTION
        )

        frames = trajectory["frames"]

        checks.check(
            bool(frames),
            "EMPTY_EXECUTION_SEQUENCE",
            "No frames available for rendering.",
            "frames"
        )

        checks.check(
            capabilities.get(
                "source_video_verified"
            ) is True,
            "SOURCE_VIDEO_NOT_VERIFIED",
            "Source video has not been verified.",
            "source_video"
        )

        checks.check(
            capabilities.get(
                "renderer_verified"
            ) is True,
            "RENDERER_NOT_VERIFIED",
            "Renderer capabilities are not verified.",
            "renderer"
        )

        checks.check(
            capabilities.get(
                "output_writer_verified"
            ) is True,
            "OUTPUT_WRITER_NOT_VERIFIED",
            "Output video writer is not verified.",
            "output_writer"
        )

        checks.check(
            capabilities.get(
                "audio_pipeline_verified"
            ) is True,
            "AUDIO_PIPELINE_NOT_VERIFIED",
            "Audio preservation pipeline is not verified.",
            "audio_pipeline"
        )

        supported_layouts = set(
            capabilities.get(
                "supported_layouts",
                []
            )
        )

        supported_effects = set(
            capabilities.get(
                "supported_effects",
                []
            )
        )

        checks.check(
            background_effect in supported_effects,
            "UNSUPPORTED_RENDER_EFFECT",
            "Requested effect is unsupported.",
            "background_effect"
        )

        for frame in frames:

            frame_id = frame["frame_id"]

            path = f"frames[{frame_id}]"

            layout = frame["layout"]

            if not checks.check(
                layout != "none",
                "MISSING_FRAME_EXECUTION_GEOMETRY",
                "Frame requires recovery or fallback.",
                path,
                recoverable=True
            ):

                continue

            checks.check(
                layout in supported_layouts,
                "UNSUPPORTED_RENDER_LAYOUT",
                "Renderer does not support this layout.",
                path
            )

            if layout == "fit_with_blur":

                checks.check(
                    "blur" in supported_effects,
                    "BLUR_RENDERER_UNAVAILABLE",
                    "Blur background renderer is unavailable.",
                    path
                )

            # Selective blur and background removal
            # require verified masks.
            #
            # Full-source fit-with-blur does not.

            requires_masks = (
                background_effect == "remove"
                or (
                    background_effect == "blur"
                    and layout != "fit_with_blur"
                )
            )

            if requires_masks:

                checks.check(
                    False,
                    "MASK_VERIFICATION_REQUIRED",
                    "Mask decoding and identity verification "
                    "must be implemented before execution.",
                    path
                )

        return checks.result()

    def validate(self, plan, context):

        metadata = context.scene_metadata

        trajectory = metadata.get("trajectory")

        if not isinstance(trajectory, dict):

            checks = CheckCollector(
                ValidationStage.EXECUTION
            )

            checks.check(
                False,
                "MISSING_EXECUTION_TRAJECTORY",
                "Execution trajectory is unavailable.",
                "trajectory"
            )

            return checks.result()

        return self.validate_trajectory(
            trajectory,

            metadata.get(
                "renderer_capabilities",
                {}
            ),

            plan["background_effect"]
        )

    def __call__(self, plan, context):

        return self.validate(plan, context)


# ==========================================
# 7. SYNTHETIC TEST DATA
# ==========================================

def build_synthetic_data():

    video_info = {
        "width": 1920,
        "height": 1080,
        "fps": 30.0
    }

    subject = [800, 200, 1000, 900]

    crop = [600, 12, 1194, 1068]

    scene = {
        "scene_id": 1,
        "start_frame": 0,
        "end_frame": 1,

        "persistent_objects": [
            {
                "object_id": "S1_ID1",

                "trajectory": [
                    {
                        "frame_id": 0,
                        "bbox": subject
                    }
                ]
            }
        ]
    }

    trajectory = {
        "scene_id": 1,

        "selected_objects": ["S1_ID1"],

        "aspect_ratio": "9:16",

        "source_width": 1920,

        "source_height": 1080,

        "fps": 30.0,

        "frames": [
            {
                "frame_id": 0,

                "layout": "single_subject",

                "viewports": [
                    {
                        "viewport_id": "main",

                        "object_ids": ["S1_ID1"],

                        "crop_bbox": crop,

                        "crop_width": 594,

                        "crop_height": 1056,

                        "camera_center": [
                            897.0,
                            540.0
                        ]
                    }
                ]
            }
        ]
    }

    return trajectory, scene, video_info


# ==========================================
# 8. OFFLINE GEOMETRY TESTS
# ==========================================

def run_geometry_tests(validator):

    results = []

    def test(
        name,
        mutate,
        expected_valid,
        expected_code=None
    ):

        trajectory, scene, info = (
            build_synthetic_data()
        )

        mutate(trajectory)

        snapshot = deepcopy(trajectory)

        result = validator.validate_trajectory(
            trajectory,
            scene,
            info
        )

        actual = (
            result.status == ValidationStatus.PASSED
        )

        codes = [
            issue.code
            for issue in result.issues
        ]

        results.append({
            "name": name,

            "passed": (
                actual == expected_valid

                and (
                    expected_code is None
                    or expected_code in codes
                )

                and trajectory == snapshot
            ),

            "validation": result.to_dict()
        })

    def viewport(trajectory):

        return trajectory["frames"][0]["viewports"][0]

    test(
        "valid_crop",
        lambda t: None,
        True
    )

    test(
        "negative_crop_coordinate",
        lambda t: viewport(t).update(
            crop_bbox=[-10, 12, 584, 1068]
        ),
        False,
        "CROP_OUT_OF_BOUNDS"
    )

    test(
        "crop_exceeds_source",
        lambda t: viewport(t).update(
            crop_bbox=[1500, 12, 2094, 1068]
        ),
        False,
        "CROP_OUT_OF_BOUNDS"
    )

    test(
        "zero_area_crop",
        lambda t: viewport(t).update(
            crop_bbox=[600, 12, 600, 1068]
        ),
        False,
        "CROP_OUT_OF_BOUNDS"
    )

    test(
        "non_integer_crop",
        lambda t: viewport(t).update(
            crop_bbox=[600.5, 12, 1194.5, 1068]
        ),
        False,
        "NON_INTEGER_CROP"
    )

    test(
        "subject_cut_off",
        lambda t: viewport(t).update(
            crop_bbox=[0, 12, 594, 1068],
            camera_center=[297, 540]
        ),
        False,
        "SUBJECT_CONTAINMENT_FAILURE"
    )

    test(
        "wrong_crop_ratio",
        lambda t: viewport(t).update(
            crop_bbox=[600, 12, 1200, 1068],
            crop_width=600,
            camera_center=[900, 540]
        ),
        False,
        "CROP_ASPECT_RATIO_MISMATCH"
    )

    test(
        "incorrect_crop_dimensions",
        lambda t: viewport(t).update(
            crop_width=100
        ),
        False,
        "CROP_DIMENSION_MISMATCH"
    )

    test(
        "incorrect_camera_center",
        lambda t: viewport(t).update(
            camera_center=[0, 0]
        ),
        False,
        "CAMERA_CENTER_MISMATCH"
    )

    test(
        "duplicate_frame",
        lambda t: t["frames"].append(
            deepcopy(t["frames"][0])
        ),
        False,
        "INVALID_FRAME_SEQUENCE"
    )

    test(
        "missing_frame",
        lambda t: t.update(frames=[]),
        False,
        "INVALID_FRAME_SEQUENCE"
    )

    test(
        "unknown_subject_assignment",
        lambda t: viewport(t).update(
            object_ids=["UNKNOWN"]
        ),
        False,
        "INVALID_SUBJECT_ASSIGNMENT"
    )

    test(
        "wrong_source_width",
        lambda t: t.update(source_width=100),
        False,
        "SOURCE_DIMENSION_MISMATCH"
    )

    test(
        "invalid_fps",
        lambda t: t.update(fps=0),
        False,
        "INVALID_TRAJECTORY_FPS"
    )

    test(
        "invalid_aspect_ratio",
        lambda t: t.update(aspect_ratio="3:7"),
        False,
        "INVALID_OUTPUT_RATIO"
    )

    test(
        "invalid_viewport_count",
        lambda t: t["frames"][0].update(
            viewports=[]
        ),
        False,
        "INVALID_VIEWPORT_COUNT"
    )

    # Regression: a bad crop must not hide independent errors.
    for name, ids, expected in [
        ("crop_only_no_cascade", ["S1_ID1"], {"CROP_OUT_OF_BOUNDS"}),
        ("crop_and_unknown_subject", ["UNKNOWN"], {"CROP_OUT_OF_BOUNDS", "INVALID_SUBJECT_ASSIGNMENT", "MISSING_SUBJECT_GEOMETRY"}),
        ("crop_and_duplicate_subject", ["S1_ID1", "S1_ID1"], {"CROP_OUT_OF_BOUNDS", "INVALID_SUBJECT_ASSIGNMENT"}),
    ]:
        t, scene, info = build_synthetic_data()
        viewport(t).update(crop_bbox=[-10, 12, 584, 1068], object_ids=ids)
        snapshot = deepcopy(t)
        result = validator.validate_trajectory(t, scene, info)
        results.append({"name": name, "passed": (
            result.status == ValidationStatus.FAILED
            and {issue.code for issue in result.issues} == expected
            and t == snapshot), "validation": result.to_dict()})

    for overlap in (False, True):
        t, scene, info = build_synthetic_data()
        obj = deepcopy(scene["persistent_objects"][0])
        obj["object_id"] = "S1_ID2"
        scene["persistent_objects"].append(obj)
        t["selected_objects"].append("S1_ID2")
        frame = t["frames"][0]
        frame["layout"] = "split_screen"
        first = viewport(t)
        first.update(crop_bbox=[-10, 0, 1205, 1080], panel_bbox=[0, 0, 1080, 960])
        second = deepcopy(first)
        second.update(viewport_id="second", object_ids=["S1_ID2"], crop_bbox=[300, 0, 1515, 1080], crop_width=1215, crop_height=1080, camera_center=[907.5, 540], panel_bbox=[0, 900 if overlap else 960, 1080, 1860 if overlap else 1920])
        frame["viewports"].append(second)
        snapshot = deepcopy(t)
        result = validator.validate_trajectory(t, scene, info)
        expected = {"CROP_OUT_OF_BOUNDS"}
        if overlap:
            expected.add("INVALID_PANEL_PARTITION")
        results.append({"name": "crop_and_panel_overlap" if overlap else "split_crop_only_no_cascade", "passed": (
            result.status == ValidationStatus.FAILED
            and {issue.code for issue in result.issues} == expected
            and t == snapshot), "validation": result.to_dict()})

    # Independent panel partition tests.

    panel_tests = {
        "valid_top_bottom_panels":
            valid_panel_partition(
                [
                    [0, 0, 1080, 960],
                    [0, 960, 1080, 1920]
                ],
                1080,
                1920
            ),

        "valid_side_by_side_panels":
            valid_panel_partition(
                [
                    [0, 0, 540, 1920],
                    [540, 0, 1080, 1920]
                ],
                1080,
                1920
            ),

        "overlapping_panels_rejected":
            not valid_panel_partition(
                [
                    [0, 0, 1080, 1000],
                    [0, 900, 1080, 1920]
                ],
                1080,
                1920
            ),

        "panel_gap_rejected":
            not valid_panel_partition(
                [
                    [0, 0, 1080, 900],
                    [0, 1000, 1080, 1920]
                ],
                1080,
                1920
            )
    }

    for name, passed in panel_tests.items():

        results.append({
            "name": name,
            "passed": passed
        })

    return results


# ==========================================
# 9. OFFLINE EXECUTION TESTS
# ==========================================

def run_execution_tests(validator):

    results = []

    # These are simulated capabilities.
    # They are NOT production verification.

    capabilities = {
        "source_video_verified": True,

        "renderer_verified": True,

        "output_writer_verified": True,

        "audio_pipeline_verified": True,

        "supported_layouts": [
            "single_subject"
        ],

        "supported_effects": [
            "none", "blur", "remove"
        ]
    }

    def test(
        name,
        changes=None,
        missing_frame=False,
        effect="none",
        expected_valid=False,
        expected_code=None
    ):

        trajectory, _, _ = (
            build_synthetic_data()
        )

        caps = deepcopy(capabilities)

        caps.update(changes or {})

        if missing_frame:

            trajectory["frames"][0].update({
                "layout": "none",
                "viewports": []
            })

        result = validator.validate_trajectory(
            trajectory,
            caps,
            effect
        )

        codes = [
            issue.code
            for issue in result.issues
        ]

        actual = (
            result.status == ValidationStatus.PASSED
        )

        results.append({
            "name": name,

            "passed": (
                actual == expected_valid

                and (
                    expected_code is None
                    or expected_code in codes
                )
            ),

            "validation": result.to_dict()
        })

    test(
        "simulated_valid_execution",
        expected_valid=True
    )

    test(
        "unverified_source_video",
        changes={
            "source_video_verified": False
        },
        expected_code="SOURCE_VIDEO_NOT_VERIFIED"
    )

    test(
        "unverified_renderer",
        changes={
            "renderer_verified": False
        },
        expected_code="RENDERER_NOT_VERIFIED"
    )

    test(
        "unverified_output_writer",
        changes={
            "output_writer_verified": False
        },
        expected_code="OUTPUT_WRITER_NOT_VERIFIED"
    )

    test(
        "unverified_audio_pipeline",
        changes={
            "audio_pipeline_verified": False
        },
        expected_code="AUDIO_PIPELINE_NOT_VERIFIED"
    )

    test(
        "unsupported_layout",
        changes={
            "supported_layouts": []
        },
        expected_code="UNSUPPORTED_RENDER_LAYOUT"
    )

    test(
        "unsupported_effect",
        changes={
            "supported_effects": []
        },
        expected_code="UNSUPPORTED_RENDER_EFFECT"
    )

    test(
        "missing_frame_geometry",
        missing_frame=True,
        expected_code="MISSING_FRAME_EXECUTION_GEOMETRY"
    )

    test(
        "unverified_background_removal_masks",
        effect="remove",
        expected_code="MASK_VERIFICATION_REQUIRED"
    )

    test(
        "unverified_selective_blur_masks",
        effect="blur",
        expected_code="MASK_VERIFICATION_REQUIRED"
    )

    return results


# ==========================================
# 10. REAL TRAJECTORY BENCHMARK
# ==========================================

def run_real_tests(
    geometry_validator,
    execution_validator,
    trajectory_bank,
    metadata
):

    scenes = {
        scene["scene_id"]: scene

        for scene in metadata["scenes"]
    }

    results = []

    for trajectory in trajectory_bank["trajectories"]:

        scene_id = trajectory["scene_id"]

        snapshot = deepcopy(trajectory)

        geometry = (
            geometry_validator.validate_trajectory(
                trajectory,
                scenes[scene_id],
                metadata["video_info"]
            )
        )

        # Production capabilities have not
        # been independently verified.

        execution = (
            execution_validator.validate_trajectory(
                trajectory,
                capabilities={},
                background_effect="none"
            )
        )

        missing_frames = sum(
            frame["layout"] == "none"

            for frame in trajectory["frames"]
        )

        results.append({
            "scene_id": scene_id,

            "aspect_ratio":
                trajectory["aspect_ratio"],

            "planning_mode":
                trajectory["planning_mode"],

            "selected_objects":
                trajectory["selected_objects"],

            "total_frames":
                len(trajectory["frames"]),

            "missing_geometry_frames":
                missing_frames,

            "geometry_passed": (
                geometry.status
                == ValidationStatus.PASSED
            ),

            "execution_blocked": (
                execution.status
                == ValidationStatus.FAILED
            ),

            "input_unchanged":
                trajectory == snapshot,

            "geometry_validation":
                geometry.to_dict(),

            "execution_validation":
                execution.to_dict()
        })

    return results


# ==========================================
# 11. UPSTREAM VALIDATION
# ==========================================

def verify_upstream():

    report = load_json(UPSTREAM_PATH)

    if report.get("phase") != "9.8.3":

        raise ValueError(
            "Incorrect semantic report phase."
        )

    summary = report["summary"]

    if not (
        summary.get(
            "semantic_validation_passed"
        ) is True

        and summary.get(
            "ready_for_geometry_validation"
        ) is True
    ):

        raise RuntimeError(
            "Semantic validation has not passed."
        )

    return True


# ==========================================
# 12. MAIN BENCHMARK
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 60)

    print(
        "GEOMETRY AND EXECUTION "
        "FEASIBILITY VALIDATION"
    )

    print("=" * 60)

    verify_upstream()

    metadata = load_json(METADATA_PATH)

    trajectory_bank = load_json(
        TRAJECTORY_PATH
    )

    geometry_validator = GeometryPlanValidator()

    execution_validator = (
        ExecutionFeasibilityValidator()
    )

    geometry_tests = run_geometry_tests(
        geometry_validator
    )

    execution_tests = run_execution_tests(
        execution_validator
    )

    offline = geometry_tests + execution_tests

    real = run_real_tests(
        geometry_validator,
        execution_validator,
        trajectory_bank,
        metadata
    )

    print("\nOFFLINE TESTS")

    for test in offline:

        print(
            f"{test['name']}: "
            f"{'PASS' if test['passed'] else 'FAIL'}"
        )

    print("\nREAL TRAJECTORY TESTS")

    for result in real:

        print(
            f"Scene {result['scene_id']} | "
            f"{result['aspect_ratio']} | "
            f"{result['planning_mode']} | "
            f"Geometry: "
            f"{result['geometry_passed']} | "
            f"Execution blocked: "
            f"{result['execution_blocked']}"
        )

    total_frames = sum(
        result["total_frames"]
        for result in real
    )

    missing_frames = sum(
        result["missing_geometry_frames"]
        for result in real
    )

    valid_frames = total_frames - missing_frames

    geometry_passed = sum(
        result["geometry_passed"]
        for result in real
    )

    execution_blocked = sum(
        result["execution_blocked"]
        for result in real
    )

    total_checks = sum(

        result["geometry_validation"][
            "checks_performed"
        ]

        + result["execution_validation"][
            "checks_performed"
        ]

        for result in real
    )

    errors = Counter()

    for result in real:

        for key in (
            "geometry_validation",
            "execution_validation"
        ):

            errors.update(
                issue["code"]

                for issue in result[key]["issues"]
            )

    passed = (
        bool(real)

        and all(
            test["passed"]
            for test in offline
        )

        and all(
            result["geometry_passed"]

            and result["execution_blocked"]

            and result["input_unchanged"]

            for result in real
        )
    )

    summary = {
        "offline_tests": len(offline),

        "passed_offline_tests": sum(
            test["passed"]
            for test in offline
        ),

        "geometry_offline_tests":
            len(geometry_tests),

        "execution_offline_tests":
            len(execution_tests),

        "trajectory_experiments": len(real),

        "passed_geometry_experiments":
            geometry_passed,

        "correctly_blocked_execution_experiments":
            execution_blocked,

        "total_frame_instances":
            total_frames,

        "frames_with_geometry":
            valid_frames,

        "missing_geometry_frames":
            missing_frames,

        "geometry_coverage_percent": (
            valid_frames / total_frames * 100
            if total_frames
            else 0.0
        ),

        "real_validation_checks":
            total_checks,

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "production_execution_authorized":
            False,

        "mask_files_verified": False,

        "rendering_verified": False,

        "geometry_execution_validation_passed":
            passed,

        "ready_for_error_classification":
            passed,

        "processing_seconds": (
            time.perf_counter() - start
        )
    }

    report = {
        "schema_version": "1.0",

        "phase": "9.8.4",

        "summary": summary,

        "error_distribution": dict(errors),

        "offline_results": offline,

        "real_trajectory_results": real,

        "limitations": [
            "Trajectory bank contains experiments, "
            "not final per-request execution plans.",

            "Production renderer capabilities "
            "remain unverified.",

            "Missing frame geometry requires recovery.",

            "Mask decoding and verification "
            "remain unimplemented.",

            "Execution tests use simulated capabilities.",

            "No actual video rendering is performed."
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