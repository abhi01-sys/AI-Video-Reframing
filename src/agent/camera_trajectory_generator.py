import json
import math
import time

from pathlib import Path
from statistics import mean
from collections import Counter, defaultdict

from src.agent.subject_geometry_analyzer import (
    SubjectGeometryAnalyzer,
    validate_bbox
)

from src.agent.single_subject_layout_planner import (
    ASPECT_RATIOS,
    DEFAULT_PADDING,
    find_adaptive_crop
)

from src.agent.multi_subject_layout_planner import (
    plan_group_frame
)

from src.agent.split_screen_planner import (
    plan_split_frame
)


REPORT_PATH = Path(
    "output/camera_trajectory_test.json"
)

METADATA_PATH = Path(
    "output/semantic_metadata/unified_scene_metadata.json"
)

EPSILON = 1e-8


# ==========================================
# 1. BASIC CAMERA GEOMETRY
# ==========================================

def calculate_center(bbox):

    return [
        (bbox[0] + bbox[2]) / 2,
        (bbox[1] + bbox[3]) / 2
    ]


def calculate_enclosing_bbox(bboxes):

    if not bboxes:
        raise ValueError("No bounding boxes supplied.")

    return [
        min(b[0] for b in bboxes),
        min(b[1] for b in bboxes),
        max(b[2] for b in bboxes),
        max(b[3] for b in bboxes)
    ]


def calculate_origin_bounds(
    required_bbox,
    crop_width,
    crop_height,
    source_width,
    source_height
):

    x1, y1, x2, y2 = required_bbox

    bounds = {
        "min_x": max(
            0,
            math.ceil(x2 - crop_width)
        ),

        "max_x": min(
            source_width - crop_width,
            math.floor(x1)
        ),

        "min_y": max(
            0,
            math.ceil(y2 - crop_height)
        ),

        "max_y": min(
            source_height - crop_height,
            math.floor(y1)
        )
    }

    if (
        bounds["min_x"] > bounds["max_x"]
        or bounds["min_y"] > bounds["max_y"]
    ):
        return None

    return bounds


def origin_is_valid(origin, bounds):

    x, y = origin

    return (
        bounds["min_x"] <= x <= bounds["max_x"]
        and
        bounds["min_y"] <= y <= bounds["max_y"]
    )


def contains_bbox(region, bbox):

    return (
        region[0] <= bbox[0] + EPSILON
        and region[1] <= bbox[1] + EPSILON
        and region[2] >= bbox[2] - EPSILON
        and region[3] >= bbox[3] - EPSILON
    )


# ==========================================
# 2. CAMERA MOVEMENT MATHEMATICS
# ==========================================

def calculate_derivative(
    current,
    previous,
    delta_time
):

    if (
        not math.isfinite(delta_time)
        or delta_time <= 0
    ):
        raise ValueError("Invalid time interval.")

    return [
        (current[0] - previous[0]) / delta_time,
        (current[1] - previous[1]) / delta_time
    ]


def vector_magnitude(vector):

    if vector is None:
        return None

    return math.hypot(
        vector[0],
        vector[1]
    )


# ==========================================
# 3. CREATE CAMERA VIEWPORT RECORD
# ==========================================

def build_viewport(
    viewport_id,
    object_ids,
    crop_bbox,
    required_bbox,
    source_width,
    source_height
):

    if not validate_bbox(
        crop_bbox,
        source_width,
        source_height
    ):
        raise ValueError("Invalid camera crop.")

    if not validate_bbox(
        required_bbox,
        source_width,
        source_height
    ):
        raise ValueError("Invalid required region.")

    if not all(
        type(value) is int
        for value in crop_bbox
    ):
        raise ValueError(
            "Camera crop must use integer coordinates."
        )

    crop_width = crop_bbox[2] - crop_bbox[0]
    crop_height = crop_bbox[3] - crop_bbox[1]

    bounds = calculate_origin_bounds(
        required_bbox,
        crop_width,
        crop_height,
        source_width,
        source_height
    )

    if bounds is None:
        raise ValueError(
            "No feasible camera origin."
        )

    origin = crop_bbox[:2]

    if not origin_is_valid(origin, bounds):
        raise ValueError(
            "Raw camera origin violates constraints."
        )

    return {
        "viewport_id": viewport_id,

        "object_ids": list(object_ids),

        "crop_bbox": list(crop_bbox),

        "required_bbox": list(required_bbox),

        "crop_width": crop_width,

        "crop_height": crop_height,

        "camera_origin": origin,

        "camera_center":
            calculate_center(crop_bbox),

        "origin_bounds": bounds,

        "horizontal_movement_range": (
            bounds["max_x"] - bounds["min_x"]
        ),

        "vertical_movement_range": (
            bounds["max_y"] - bounds["min_y"]
        ),

        "velocity": None,

        "speed": None,

        "acceleration": None,

        "acceleration_magnitude": None,

        "jerk": None,

        "jerk_magnitude": None,

        "segment_id": None
    }


# ==========================================
# 4. FRAME LAYOUT TO CAMERA VIEWPORTS
# ==========================================

def extract_frame_viewports(
    subjects,
    source_width,
    source_height,
    aspect_ratio,
    planning_mode
):

    result = {
        "layout": "none",
        "arrangement": None,
        "viewports": [],
        "reason": None
    }

    # Do not invent missing subject positions.
    if any(
        bbox is None
        or not validate_bbox(
            bbox,
            source_width,
            source_height
        )
        for bbox in subjects.values()
    ):

        result["reason"] = (
            "Missing or invalid subject geometry."
        )

        return result

    # --------------------------------------
    # SINGLE SUBJECT
    # --------------------------------------

    if planning_mode == "single_subject":

        if len(subjects) != 1:
            raise ValueError(
                "Exactly one subject required."
            )

        object_id, bbox = next(
            iter(subjects.items())
        )

        crop = find_adaptive_crop(
            bbox,
            source_width,
            source_height,
            aspect_ratio,
            DEFAULT_PADDING
        )

        if crop is None:

            result["layout"] = "fit_with_blur"

        else:

            result["layout"] = "single_subject"

            result["viewports"].append(
                build_viewport(
                    "main",
                    [object_id],
                    crop["crop_bbox"],
                    crop["padded_bbox"],
                    source_width,
                    source_height
                )
            )

    # --------------------------------------
    # MULTIPLE SUBJECTS
    # --------------------------------------

    elif planning_mode == "multi_subject":

        plan = plan_group_frame(
            subjects,
            source_width,
            source_height,
            aspect_ratio
        )

        result["layout"] = plan["layout"]

        if plan["layout"] == "multi_subject":

            result["viewports"].append(
                build_viewport(
                    "main",
                    list(subjects),
                    plan["crop_bbox"],
                    plan["padded_bbox"],
                    source_width,
                    source_height
                )
            )

    # --------------------------------------
    # SPLIT-SCREEN
    # --------------------------------------

    elif planning_mode == "split_screen":

        plan = plan_split_frame(
            subjects,
            source_width,
            source_height,
            aspect_ratio
        )

        result["layout"] = plan["layout"]

        result["arrangement"] = (
            plan["arrangement"]
        )

        if plan["layout"] == "split_screen":

            for panel in plan["panels"]:

                viewport = build_viewport(
                    f"panel_{panel['panel_id']}",
                    [panel["object_id"]],
                    panel["source_viewport"],
                    panel["padded_bbox"],
                    source_width,
                    source_height
                )

                viewport["panel_bbox"] = (
                    panel["panel_bbox"]
                )

                result["viewports"].append(
                    viewport
                )

    else:

        raise ValueError(
            "Unsupported planning mode."
        )

    # --------------------------------------
    # STATIC FULL-SOURCE FALLBACK
    # --------------------------------------

    if result["layout"] == "fit_with_blur":

        full_frame = [
            0,
            0,
            source_width,
            source_height
        ]

        result["viewports"].append(
            build_viewport(
                "main",
                list(subjects),
                full_frame,
                calculate_enclosing_bbox(
                    list(subjects.values())
                ),
                source_width,
                source_height
            )
        )

    result["reason"] = (
        "Camera geometry extracted."
    )

    return result


# ==========================================
# 5. CONTINUOUS TRAJECTORY SEGMENTATION
# ==========================================

def viewport_signature(frame, viewport):

    return (
        frame["layout"],
        frame["arrangement"],
        viewport["viewport_id"],
        tuple(viewport["object_ids"]),
        viewport["crop_width"],
        viewport["crop_height"],
        tuple(viewport.get("panel_bbox", []))
    )


def attach_camera_motion(frames, fps):

    if (
        type(fps) not in (int, float)
        or not math.isfinite(fps)
        or fps <= 0
    ):
        raise ValueError("Invalid FPS.")

    previous_states = {}

    segment_counter = 0

    for frame in frames:

        frame_id = frame["frame_id"]

        frame["timestamp"] = frame_id / fps

        current_states = {}

        for viewport in frame["viewports"]:

            signature = viewport_signature(
                frame,
                viewport
            )

            previous = previous_states.get(
                signature
            )

            # Reset all derivatives before
            # calculating current movement.
            for key in (
                "velocity",
                "speed",
                "acceleration",
                "acceleration_magnitude",
                "jerk",
                "jerk_magnitude"
            ):
                viewport[key] = None

            # Start a new segment after a gap,
            # layout change or crop-size change.
            if (
                previous is None
                or previous["frame_id"] != frame_id - 1
            ):

                segment_counter += 1

                viewport["segment_id"] = (
                    segment_counter
                )

            else:

                old = previous["viewport"]

                viewport["segment_id"] = (
                    old["segment_id"]
                )

                delta_time = 1 / fps

                velocity = calculate_derivative(
                    viewport["camera_center"],
                    old["camera_center"],
                    delta_time
                )

                viewport["velocity"] = velocity

                viewport["speed"] = (
                    vector_magnitude(velocity)
                )

                if old["velocity"] is not None:

                    acceleration = (
                        calculate_derivative(
                            velocity,
                            old["velocity"],
                            delta_time
                        )
                    )

                    viewport["acceleration"] = (
                        acceleration
                    )

                    viewport[
                        "acceleration_magnitude"
                    ] = vector_magnitude(
                        acceleration
                    )

                    if old["acceleration"] is not None:

                        jerk = calculate_derivative(
                            acceleration,
                            old["acceleration"],
                            delta_time
                        )

                        viewport["jerk"] = jerk

                        viewport["jerk_magnitude"] = (
                            vector_magnitude(jerk)
                        )

            current_states[signature] = {
                "frame_id": frame_id,
                "viewport": viewport
            }

        previous_states = current_states

    return segment_counter


# ==========================================
# 6. MOVEMENT METRICS
# ==========================================

def summarize_values(values):

    values = [
        value
        for value in values
        if value is not None
    ]

    return {
        "sample_count": len(values),

        "mean": mean(values)
        if values else None,

        "maximum": max(values)
        if values else None,

        "rms": math.sqrt(
            mean(value ** 2 for value in values)
        ) if values else None
    }


def summarize_motion(frames, fps):

    viewports = [
        viewport
        for frame in frames
        for viewport in frame["viewports"]
    ]

    segments = defaultdict(list)

    for viewport in viewports:

        segments[
            viewport["segment_id"]
        ].append(viewport)

    speed_values = [
        viewport["speed"]
        for viewport in viewports
    ]

    acceleration_values = [
        viewport["acceleration_magnitude"]
        for viewport in viewports
    ]

    jerk_values = [
        viewport["jerk_magnitude"]
        for viewport in viewports
    ]

    return {
        "viewport_instances": len(viewports),

        "continuous_segments": len(segments),

        "segment_lengths": [
            len(segment)
            for segment in segments.values()
        ],

        "speed_pixels_per_second":
            summarize_values(speed_values),

        "acceleration_pixels_per_second_squared":
            summarize_values(acceleration_values),

        "jerk_pixels_per_second_cubed":
            summarize_values(jerk_values),

        "total_camera_travel_pixels": sum(
            speed / fps
            for speed in speed_values
            if speed is not None
        ),

        "horizontal_movement_range":
            summarize_values([
                v["horizontal_movement_range"]
                for v in viewports
            ]),

        "vertical_movement_range":
            summarize_values([
                v["vertical_movement_range"]
                for v in viewports
            ])
    }


# ==========================================
# 7. TRAJECTORY VALIDATION
# ==========================================

def validate_trajectory(
    frames,
    source_width,
    source_height,
    fps
):

    total_checks = 0
    passed_checks = 0

    errors = []

    previous_segments = {}

    def check(condition, name, frame_id):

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

    for index, frame in enumerate(frames):

        frame_id = frame["frame_id"]

        check(
            math.isclose(
                frame["timestamp"],
                frame_id / fps
            ),
            "timestamp_correct",
            frame_id
        )

        if index > 0:

            check(
                frame_id
                == frames[index - 1]["frame_id"] + 1,
                "frame_sequence",
                frame_id
            )

        expected_count = {
            "none": 0,
            "single_subject": 1,
            "multi_subject": 1,
            "split_screen": 2,
            "fit_with_blur": 1
        }

        check(
            len(frame["viewports"])
            == expected_count.get(
                frame["layout"], -1
            ),
            "viewport_count",
            frame_id
        )

        assigned_ids = [
            object_id
            for viewport in frame["viewports"]
            for object_id in viewport["object_ids"]
        ]

        if frame["layout"] != "none":

            check(
                sorted(assigned_ids)
                == sorted(frame["selected_objects"]),
                "subject_assignment",
                frame_id
            )

        for viewport in frame["viewports"]:

            crop = viewport["crop_bbox"]

            check(
                validate_bbox(
                    crop,
                    source_width,
                    source_height
                ),
                "valid_crop",
                frame_id
            )

            check(
                contains_bbox(
                    crop,
                    viewport["required_bbox"]
                ),
                "required_region_preserved",
                frame_id
            )

            check(
                origin_is_valid(
                    viewport["camera_origin"],
                    viewport["origin_bounds"]
                ),
                "origin_inside_bounds",
                frame_id
            )

            check(
                viewport["camera_center"]
                == calculate_center(crop),
                "camera_center_correct",
                frame_id
            )

            for object_id in viewport["object_ids"]:

                check(
                    contains_bbox(
                        crop,
                        frame["subject_bboxes"][object_id]
                    ),
                    "individual_subject_preserved",
                    frame_id
                )

            segment_id = viewport["segment_id"]

            previous = previous_segments.get(
                segment_id
            )

            if previous is None:

                check(
                    viewport["velocity"] is None
                    and viewport["acceleration"] is None
                    and viewport["jerk"] is None,
                    "segment_derivatives_reset",
                    frame_id
                )

            else:

                old = previous["viewport"]

                check(
                    previous["frame_id"] == frame_id - 1,
                    "segment_continuity",
                    frame_id
                )

                check(
                    previous["signature"]
                    == viewport_signature(frame, viewport),
                    "segment_signature_consistent",
                    frame_id
                )

                expected_velocity = (
                    calculate_derivative(
                        viewport["camera_center"],
                        old["camera_center"],
                        1 / fps
                    )
                )

                check(
                    viewport["velocity"]
                    == expected_velocity,
                    "velocity_correct",
                    frame_id
                )

                expected_acceleration = None

                if old["velocity"] is not None:

                    expected_acceleration = (
                        calculate_derivative(
                            expected_velocity,
                            old["velocity"],
                            1 / fps
                        )
                    )

                check(
                    viewport["acceleration"]
                    == expected_acceleration,
                    "acceleration_correct",
                    frame_id
                )

                expected_jerk = None

                if (
                    expected_acceleration is not None
                    and old["acceleration"] is not None
                ):

                    expected_jerk = (
                        calculate_derivative(
                            expected_acceleration,
                            old["acceleration"],
                            1 / fps
                        )
                    )

                check(
                    viewport["jerk"] == expected_jerk,
                    "jerk_correct",
                    frame_id
                )

            if frame["layout"] == "fit_with_blur":

                check(
                    crop == [
                        0, 0,
                        source_width,
                        source_height
                    ],
                    "static_full_source",
                    frame_id
                )

            previous_segments[segment_id] = {
                "frame_id": frame_id,
                "viewport": viewport,
                "signature":
                    viewport_signature(frame, viewport)
            }

    return {
        "total_checks": total_checks,

        "passed_checks": passed_checks,

        "errors": errors,

        "passed": total_checks == passed_checks
    }


# ==========================================
# 8. SCENE-LEVEL CAMERA GENERATOR
# ==========================================

class CameraTrajectoryGenerator:

    def __init__(self):

        self.geometry_analyzer = (
            SubjectGeometryAnalyzer()
        )

        metadata = json.loads(
            METADATA_PATH.read_text(
                encoding="utf-8"
            )
        )

        self.fps = metadata["video_info"]["fps"]

    def generate(
        self,
        scene_id,
        object_ids,
        aspect_ratio="9:16",
        planning_mode="single_subject"
    ):

        start = time.perf_counter()

        if (
            not object_ids
            or len(set(object_ids)) != len(object_ids)
        ):
            raise ValueError(
                "Unique subject IDs required."
            )

        expected_counts = {
            "single_subject": 1,
            "split_screen": 2
        }

        if planning_mode in expected_counts:

            if len(object_ids) != expected_counts[
                planning_mode
            ]:
                raise ValueError(
                    "Incorrect subject count."
                )

        elif planning_mode == "multi_subject":

            if len(object_ids) < 2:
                raise ValueError(
                    "At least two subjects required."
                )

        else:

            raise ValueError(
                "Unsupported planning mode."
            )

        geometry = (
            self.geometry_analyzer.analyze_subjects(
                scene_id,
                object_ids,
                aspect_ratio
            )
        )

        if geometry["geometry_status"] != "analyzed":
            raise ValueError(
                "Scene geometry unavailable."
            )

        width = geometry["source_width"]
        height = geometry["source_height"]

        frames = []

        for frame in geometry["frames"]:

            subjects = {}

            for object_id in object_ids:

                subject = frame[
                    "visible_objects"
                ].get(object_id)

                subjects[object_id] = (
                    subject["bbox"]
                    if subject is not None
                    else None
                )

            plan = extract_frame_viewports(
                subjects,
                width,
                height,
                aspect_ratio,
                planning_mode
            )

            frames.append({
                "frame_id": frame["frame_id"],

                "selected_objects": list(object_ids),

                "subject_bboxes": subjects,

                **plan
            })

        segment_count = attach_camera_motion(
            frames,
            self.fps
        )

        validation = validate_trajectory(
            frames,
            width,
            height,
            self.fps
        )

        expected_frames = list(range(
            geometry["start_frame"],
            geometry["end_frame"]
        ))

        frame_sequence_valid = (
            [f["frame_id"] for f in frames]
            == expected_frames
        )

        layout_distribution = Counter(
            frame["layout"]
            for frame in frames
        )

        layout_switches = sum(
            (
                a["layout"],
                a["arrangement"]
            ) != (
                b["layout"],
                b["arrangement"]
            )

            for a, b in zip(
                frames,
                frames[1:]
            )
        )

        return {
            "scene_id": scene_id,

            "selected_objects": object_ids,

            "aspect_ratio": aspect_ratio,

            "planning_mode": planning_mode,

            "source_width": width,

            "source_height": height,

            "fps": self.fps,

            "total_scene_frames": len(frames),

            "continuous_segments": segment_count,

            "layout_distribution":
                dict(layout_distribution),

            "layout_switches": layout_switches,

            "motion_metrics":
                summarize_motion(frames, self.fps),

            "validation": validation,

            "frame_sequence_valid":
                frame_sequence_valid,

            "passed": (
                validation["passed"]
                and frame_sequence_valid
            ),

            "smoothing_applied": False,

            "execution_verified": False,

            "processing_seconds":
                time.perf_counter() - start,

            "frames": frames
        }


# ==========================================
# 9. OFFLINE TESTS
# ==========================================

def run_offline_tests():

    records = []

    def record(name, passed):

        records.append({
            "test": name,
            "passed": bool(passed)
        })

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    record(
        "camera_center",

        calculate_center(
            [100, 200, 500, 800]
        ) == [300, 500]
    )

    record(
        "enclosing_bbox",

        calculate_enclosing_bbox([
            [100, 100, 200, 300],
            [300, 200, 500, 600]
        ]) == [100, 100, 500, 600]
    )

    bounds = calculate_origin_bounds(
        [500, 200, 800, 800],
        600,
        900,
        1920,
        1140
    )

    record(
        "horizontal_origin_bounds",

        bounds["min_x"] == 200
        and bounds["max_x"] == 500
    )

    record(
        "vertical_origin_bounds",

        bounds["min_y"] == 0
        and bounds["max_y"] == 200
    )

    record(
        "valid_camera_origin",

        origin_is_valid(
            [300, 100],
            bounds
        )
    )

    record(
        "invalid_camera_origin",

        not origin_is_valid(
            [100, 100],
            bounds
        )
    )

    record(
        "impossible_camera_bounds",

        calculate_origin_bounds(
            [100, 100, 1000, 900],
            600,
            900,
            1920,
            1140
        ) is None
    )

    record(
        "fractional_bbox_bounds",

        calculate_origin_bounds(
            [100.2, 50.1, 300.7, 250.9],
            300,
            400,
            1000,
            1000
        ) == {
            "min_x": 1,
            "max_x": 100,
            "min_y": 0,
            "max_y": 50
        }
    )

    record(
        "velocity_calculation",

        calculate_derivative(
            [110, 100],
            [100, 100],
            0.1
        ) == [100, 0]
    )

    record(
        "acceleration_calculation",

        calculate_derivative(
            [200, 0],
            [100, 0],
            0.1
        ) == [1000, 0]
    )

    record(
        "vector_magnitude",

        vector_magnitude([3, 4]) == 5
    )

    record(
        "empty_metric_samples",

        summarize_values([])["mean"] is None
    )

    # Synthetic trajectory:
    # Positions = 100, 110, 130, 160
    # FPS = 10

    frames = []

    for frame_id, x in enumerate(
        [100, 110, 130, 160]
    ):

        viewport = build_viewport(
            "main",
            ["A"],
            [x, 100, x + 300, 500],
            [250, 200, 350, 400],
            1920,
            1140
        )

        frames.append({
            "frame_id": frame_id,

            "layout": "single_subject",

            "arrangement": None,

            "selected_objects": ["A"],

            "subject_bboxes": {
                "A": [250, 200, 350, 400]
            },

            "viewports": [viewport]
        })

    segments = attach_camera_motion(
        frames,
        10
    )

    record(
        "continuous_segment",
        segments == 1
    )

    record(
        "first_velocity_undefined",

        frames[0]["viewports"][0]["velocity"]
        is None
    )

    record(
        "trajectory_velocity",

        frames[1]["viewports"][0]["velocity"]
        == [100, 0]
    )

    record(
        "trajectory_acceleration",

        frames[2]["viewports"][0]["acceleration"]
        == [1000, 0]
    )

    record(
        "trajectory_jerk",

        frames[3]["viewports"][0]["jerk"]
        == [0, 0]
    )

    record(
        "synthetic_trajectory_validation",

        validate_trajectory(
            frames,
            1920,
            1140,
            10
        )["passed"]
    )

    # Missing frame geometry must break continuity.
    frames[1]["viewports"] = []
    frames[1]["layout"] = "none"

    segments = attach_camera_motion(
        frames,
        10
    )

    record(
        "missing_geometry_breaks_segment",
        segments == 2
    )

    record(
        "velocity_reset_after_gap",

        frames[2]["viewports"][0]["velocity"]
        is None
    )

    record(
        "gap_trajectory_validation",

        validate_trajectory(
            frames,
            1920,
            1140,
            10
        )["passed"]
    )

    # Test missing subject handling.
    missing = extract_frame_viewports(
        {"A": None},
        1920,
        1140,
        "9:16",
        "single_subject"
    )

    record(
        "missing_subject_abstention",

        missing["layout"] == "none"
        and not missing["viewports"]
    )

    # Static full-source fallback.
    fallback = extract_frame_viewports(
        {"A": [0, 0, 1920, 1140]},
        1920,
        1140,
        "9:16",
        "single_subject"
    )

    record(
        "fallback_static_origin",

        fallback["layout"] == "fit_with_blur"

        and fallback["viewports"][0][
            "origin_bounds"
        ] == {
            "min_x": 0,
            "max_x": 0,
            "min_y": 0,
            "max_y": 0
        }
    )

    return records


# ==========================================
# 10. REAL VIDEO BENCHMARK
# ==========================================

def run_real_benchmark(generator):

    single_subjects = [
        (1, ["S1_ID2"]),
        (2, ["S2_ID1"]),
        (3, ["S3_ID1"]),
        (4, ["S4_ID1"]),
        (5, ["S5_ID1"]),
        (6, ["S6_ID1"]),
        (7, ["S7_ID2"])
    ]

    groups = [
        (5, ["S5_ID1", "S5_ID5"]),
        (7, ["S7_ID2", "S7_ID3"])
    ]

    experiments = [

        (scene_id, ids, "single_subject")

        for scene_id, ids in single_subjects
    ]

    experiments.append(
        (5, ["S5_ID3"], "single_subject")
    )

    for scene_id, ids in groups:

        experiments.append(
            (scene_id, ids, "multi_subject")
        )

        experiments.append(
            (scene_id, ids, "split_screen")
        )

    results = []

    for ratio in ASPECT_RATIOS:

        print(f"\nASPECT RATIO: {ratio}")
        print("-" * 70)

        for scene_id, ids, mode in experiments:

            result = generator.generate(
                scene_id,
                ids,
                ratio,
                mode
            )

            results.append(result)

            metrics = result["motion_metrics"]

            speed = metrics[
                "speed_pixels_per_second"
            ]["mean"]

            speed_text = (
                f"{speed:.2f}"
                if speed is not None
                else "N/A"
            )

            print(
                f"Scene {scene_id} | "
                f"{mode} | "
                f"Segments: {result['continuous_segments']} | "
                f"Mean speed: {speed_text} px/s | "
                f"{'PASS' if result['passed'] else 'FAIL'}"
            )

    return results


# ==========================================
# 11. BENCHMARK SUMMARIES
# ==========================================

def summarize_modes(results):

    summaries = {}

    for mode in (
        "single_subject",
        "multi_subject",
        "split_screen"
    ):

        selected = [
            item
            for item in results
            if item["planning_mode"] == mode
        ]

        frames = [
            frame
            for item in selected
            for frame in item["frames"]
        ]

        viewports = [
            viewport
            for frame in frames
            for viewport in frame["viewports"]
        ]

        summaries[mode] = {
            "experiments": len(selected),

            "frame_instances": len(frames),

            "viewport_instances": len(viewports),

            "continuous_segments": sum(
                item["continuous_segments"]
                for item in selected
            ),

            "layout_switches": sum(
                item["layout_switches"]
                for item in selected
            ),

            "speed": summarize_values([
                v["speed"]
                for v in viewports
            ]),

            "acceleration": summarize_values([
                v["acceleration_magnitude"]
                for v in viewports
            ]),

            "jerk": summarize_values([
                v["jerk_magnitude"]
                for v in viewports
            ])
        }

    return summaries


# ==========================================
# 12. MAIN
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 70)
    print("CAMERA TRAJECTORY GENERATION")
    print("=" * 70)

    offline = run_offline_tests()

    failed_tests = [
        item["test"]
        for item in offline
        if not item["passed"]
    ]

    if failed_tests:

        raise RuntimeError(
            f"Offline tests failed: {failed_tests}"
        )

    generator = CameraTrajectoryGenerator()

    results = run_real_benchmark(
        generator
    )

    passed = all(
        item["passed"]
        for item in results
    )

    summary = {
        "offline_tests": len(offline),

        "passed_offline_tests": sum(
            item["passed"]
            for item in offline
        ),

        "real_trajectory_experiments":
            len(results),

        "passed_real_experiments": sum(
            item["passed"]
            for item in results
        ),

        "total_validation_checks": sum(
            item["validation"]["total_checks"]
            for item in results
        ),

        "passed_validation_checks": sum(
            item["validation"]["passed_checks"]
            for item in results
        ),

        "total_frame_instances": sum(
            item["total_scene_frames"]
            for item in results
        ),

        "total_viewport_instances": sum(
            item["motion_metrics"]["viewport_instances"]
            for item in results
        ),

        "total_continuous_segments": sum(
            item["continuous_segments"]
            for item in results
        ),

        "average_scene_processing_ms": mean(
            item["processing_seconds"] * 1000
            for item in results
        ),

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "trajectory_generation_passed": passed,

        "smoothing_applied": False,

        "layout_hysteresis_applied": False,

        "execution_verified": False,

        "total_benchmark_seconds":
            time.perf_counter() - start
    }

    report = {
        "schema_version": "1.0",

        "phase": "9.7.6.1",

        "fps": generator.fps,

        "summary": summary,

        "mode_summaries":
            summarize_modes(results),

        "offline_tests": offline,

        "trajectory_results": results,

        "limitations": [
            "Predicted bounding boxes are used.",

            "Existing layout planners are reused.",

            "Raw camera positions are not smoothed.",

            "Missing subject geometry breaks continuity.",

            "Layout transitions are not stabilized.",

            "Motion across layout transitions is excluded.",

            "Static fallback viewports are included "
            "in aggregate motion statistics.",

            "User camera preferences are not enforced.",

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

    print("\n" + "=" * 70)
    print("CAMERA TRAJECTORY BENCHMARK")
    print("=" * 70)

    print(json.dumps(summary, indent=4))

    print("\nMOTION SUMMARIES")

    print(json.dumps(
        report["mode_summaries"],
        indent=4
    ))

    print(f"\nReport saved: {REPORT_PATH}")

    if not passed:
        raise SystemExit(1)

    return report


if __name__ == "__main__":

    main()