import json
import math
import time

from pathlib import Path
from itertools import combinations
from statistics import mean


# ==========================================
# 1. CONFIGURATION
# ==========================================

METADATA_PATH = Path(
    "output/semantic_metadata/unified_scene_metadata.json"
)

REPORT_PATH = Path(
    "output/subject_geometry_test.json"
)

ASPECT_RATIOS = {
    "9:16": 9 / 16,
    "16:9": 16 / 9,
    "1:1": 1.0,
    "4:5": 4 / 5
}

EPSILON = 1e-9


# ==========================================
# 2. BOUNDING BOX VALIDATION
# ==========================================

def validate_bbox(bbox, frame_width, frame_height):

    if not isinstance(bbox, (list, tuple)):
        return False

    if len(bbox) != 4:
        return False

    if not all(
        type(value) in (int, float)
        and math.isfinite(value)
        for value in bbox
    ):
        return False

    x1, y1, x2, y2 = bbox

    return (
        0 <= x1 < x2 <= frame_width
        and 0 <= y1 < y2 <= frame_height
    )


# ==========================================
# 3. INDIVIDUAL SUBJECT GEOMETRY
# ==========================================

def calculate_bbox_geometry(
    bbox,
    frame_width,
    frame_height
):

    if not validate_bbox(
        bbox,
        frame_width,
        frame_height
    ):
        raise ValueError(
            f"Invalid bounding box: {bbox}"
        )

    x1, y1, x2, y2 = bbox

    width = x2 - x1
    height = y2 - y1

    area = width * height

    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    frame_area = frame_width * frame_height

    return {
        "bbox": list(bbox),

        "width": width,
        "height": height,
        "area": area,

        "center": [
            center_x,
            center_y
        ],

        "normalized_center": [
            center_x / frame_width,
            center_y / frame_height
        ],

        "normalized_width":
            width / frame_width,

        "normalized_height":
            height / frame_height,

        "normalized_area":
            area / frame_area,

        "bbox_aspect_ratio":
            width / height,

        "frame_area_percent":
            area / frame_area * 100
    }


# ==========================================
# 4. INTERSECTION AND IOU
# ==========================================

def calculate_intersection_area(
    bbox_a,
    bbox_b
):

    x1 = max(bbox_a[0], bbox_b[0])
    y1 = max(bbox_a[1], bbox_b[1])

    x2 = min(bbox_a[2], bbox_b[2])
    y2 = min(bbox_a[3], bbox_b[3])

    width = max(0, x2 - x1)
    height = max(0, y2 - y1)

    return width * height


def calculate_iou(bbox_a, bbox_b):

    area_a = (
        (bbox_a[2] - bbox_a[0])
        * (bbox_a[3] - bbox_a[1])
    )

    area_b = (
        (bbox_b[2] - bbox_b[0])
        * (bbox_b[3] - bbox_b[1])
    )

    intersection = calculate_intersection_area(
        bbox_a,
        bbox_b
    )

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# ==========================================
# 5. ENCLOSING BOUNDING BOX
# ==========================================

def calculate_enclosing_bbox(bboxes):

    if not bboxes:
        raise ValueError(
            "At least one bounding box is required."
        )

    return [
        min(bbox[0] for bbox in bboxes),
        min(bbox[1] for bbox in bboxes),
        max(bbox[2] for bbox in bboxes),
        max(bbox[3] for bbox in bboxes)
    ]


# ==========================================
# 6. PAIRWISE SPATIAL RELATIONSHIP
# ==========================================

def calculate_spatial_relationship(
    geometry_a,
    geometry_b,
    frame_width,
    frame_height
):

    ax, ay = geometry_a["center"]
    bx, by = geometry_b["center"]

    horizontal_distance = abs(ax - bx)
    vertical_distance = abs(ay - by)

    center_distance = math.hypot(
        horizontal_distance,
        vertical_distance
    )

    frame_diagonal = math.hypot(
        frame_width,
        frame_height
    )

    bbox_a = geometry_a["bbox"]
    bbox_b = geometry_b["bbox"]

    horizontal_gap = max(
        0,
        bbox_a[0] - bbox_b[2],
        bbox_b[0] - bbox_a[2]
    )

    vertical_gap = max(
        0,
        bbox_a[1] - bbox_b[3],
        bbox_b[1] - bbox_a[3]
    )

    enclosing_bbox = calculate_enclosing_bbox(
        [bbox_a, bbox_b]
    )

    enclosing_geometry = calculate_bbox_geometry(
        enclosing_bbox,
        frame_width,
        frame_height
    )

    return {
        "center_distance":
            center_distance,

        "horizontal_center_distance":
            horizontal_distance,

        "vertical_center_distance":
            vertical_distance,

        "normalized_center_distance":
            center_distance / frame_diagonal,

        "horizontal_bbox_gap":
            horizontal_gap,

        "vertical_bbox_gap":
            vertical_gap,

        "minimum_bbox_distance":
            math.hypot(
                horizontal_gap,
                vertical_gap
            ),

        "iou":
            calculate_iou(
                bbox_a,
                bbox_b
            ),

        "enclosing_bbox":
            enclosing_bbox,

        "enclosing_width":
            enclosing_geometry["width"],

        "enclosing_height":
            enclosing_geometry["height"],

        "enclosing_area":
            enclosing_geometry["area"]
    }


# ==========================================
# 7. MAXIMUM THEORETICAL CROP
# ==========================================

def calculate_max_crop(
    frame_width,
    frame_height,
    aspect_ratio
):

    if aspect_ratio not in ASPECT_RATIOS:
        raise ValueError(
            f"Unsupported aspect ratio: {aspect_ratio}"
        )

    if (
        type(frame_width) is not int
        or type(frame_height) is not int
        or frame_width <= 0
        or frame_height <= 0
    ):
        raise ValueError(
            "Invalid source dimensions."
        )

    ratio = ASPECT_RATIOS[aspect_ratio]

    crop_width = min(
        frame_width,
        frame_height * ratio
    )

    crop_height = min(
        frame_height,
        frame_width / ratio
    )

    return {
        "aspect_ratio": aspect_ratio,

        "maximum_crop_width":
            crop_width,

        "maximum_crop_height":
            crop_height,

        "maximum_crop_area":
            crop_width * crop_height,

        "source_area_retained_percent":
            (
                crop_width * crop_height
                / (frame_width * frame_height)
                * 100
            )
    }


# ==========================================
# 8. THEORETICAL CROP FEASIBILITY
# ==========================================

def evaluate_crop_feasibility(
    bbox,
    frame_width,
    frame_height,
    aspect_ratio
):

    geometry = calculate_bbox_geometry(
        bbox,
        frame_width,
        frame_height
    )

    crop = calculate_max_crop(
        frame_width,
        frame_height,
        aspect_ratio
    )

    required_width = geometry["width"]
    required_height = geometry["height"]

    available_width = crop[
        "maximum_crop_width"
    ]

    available_height = crop[
        "maximum_crop_height"
    ]

    width_fits = (
        required_width
        <= available_width + EPSILON
    )

    height_fits = (
        required_height
        <= available_height + EPSILON
    )

    feasible = width_fits and height_fits

    return {
        **crop,

        "required_width":
            required_width,

        "required_height":
            required_height,

        "width_fits":
            width_fits,

        "height_fits":
            height_fits,

        "theoretically_feasible":
            feasible,

        "horizontal_overflow_pixels":
            max(
                0,
                required_width - available_width
            ),

        "vertical_overflow_pixels":
            max(
                0,
                required_height - available_height
            ),

        "width_utilization":
            required_width / available_width,

        "height_utilization":
            required_height / available_height,

        "padding_applied": False,

        "integer_crop_verified": False,

        "camera_constraints_verified": False,

        "execution_feasibility": "pending"
    }


# ==========================================
# 9. SUBJECT GEOMETRY ANALYZER
# ==========================================

class SubjectGeometryAnalyzer:

    def __init__(
        self,
        metadata_path=METADATA_PATH
    ):

        self.metadata_path = Path(
            metadata_path
        )

        with self.metadata_path.open(
            "r",
            encoding="utf-8-sig"
        ) as file:

            self.metadata = json.load(file)

        self.video_info = self.metadata[
            "video_info"
        ]

        self.frame_width = self.video_info[
            "width"
        ]

        self.frame_height = self.video_info[
            "height"
        ]

        self.total_frames = self.video_info[
            "total_frames"
        ]

        self.scenes = {}

        for scene in self.metadata["scenes"]:

            scene_id = scene["scene_id"]

            if scene_id in self.scenes:

                raise ValueError(
                    f"Duplicate scene: {scene_id}"
                )

            if not (
                0 <= scene["start_frame"]
                < scene["end_frame"]
                <= self.total_frames
            ):

                raise ValueError(
                    f"Invalid scene interval: {scene_id}"
                )

            self.scenes[scene_id] = scene

        self.geometry_cache = {}


    # --------------------------------------
    # Retrieve scene
    # --------------------------------------

    def get_scene(self, scene_id):

        if scene_id not in self.scenes:

            raise ValueError(
                f"Unknown scene: {scene_id}"
            )

        return self.scenes[scene_id]


    # --------------------------------------
    # Retrieve persistent object
    # --------------------------------------

    def get_object(
        self,
        scene_id,
        object_id
    ):

        scene = self.get_scene(scene_id)

        matches = [

            obj

            for obj in scene[
                "persistent_objects"
            ]

            if obj["object_id"] == object_id
        ]

        if len(matches) != 1:

            raise ValueError(
                f"Missing or duplicate object: "
                f"{object_id}"
            )

        return matches[0]


    # --------------------------------------
    # Extract trajectory geometry
    # --------------------------------------

    def extract_track_geometry(
        self,
        scene_id,
        object_id
    ):

        cache_key = (
            scene_id,
            object_id
        )

        if cache_key in self.geometry_cache:

            return self.geometry_cache[
                cache_key
            ]

        scene = self.get_scene(scene_id)

        obj = self.get_object(
            scene_id,
            object_id
        )

        trajectory = obj.get(
            "trajectory"
        )

        if not isinstance(
            trajectory,
            list
        ):

            raise ValueError(
                f"Unsupported trajectory format "
                f"for {object_id}. "
                f"Expected a list of frame records."
            )

        frame_geometry = {}

        seen_frames = set()
        duplicate_frames = set()

        invalid_records = 0

        for observation in trajectory:

            if not isinstance(
                observation,
                dict
            ):

                invalid_records += 1
                continue

            frame_id = observation.get(
                "frame_id"
            )

            bbox = observation.get(
                "bbox"
            )

            if (
                type(frame_id) is not int
                or not (
                    scene["start_frame"]
                    <= frame_id
                    < scene["end_frame"]
                )
            ):

                invalid_records += 1
                continue

            if frame_id in seen_frames:

                duplicate_frames.add(
                    frame_id
                )

                continue

            seen_frames.add(frame_id)

            if not validate_bbox(
                bbox,
                self.frame_width,
                self.frame_height
            ):

                invalid_records += 1
                continue

            geometry = calculate_bbox_geometry(
                bbox,
                self.frame_width,
                self.frame_height
            )

            frame_geometry[
                frame_id
            ] = geometry

        # Remove ambiguous duplicate observations
        for frame_id in duplicate_frames:

            frame_geometry.pop(
                frame_id,
                None
            )

        total_scene_frames = (
            scene["end_frame"]
            - scene["start_frame"]
        )

        valid_frames = len(
            frame_geometry
        )

        expected_frames = obj[
            "tracked_frames"
        ]

        geometry_status = (
            "available"

            if (
                valid_frames > 0
                and invalid_records == 0
                and not duplicate_frames
                and valid_frames == expected_frames
            )

            else "incomplete_evidence"
        )

        geometries = list(
            frame_geometry.values()
        )

        result = {

            "scene_id": scene_id,

            "object_id": object_id,

            "label": obj["label"],

            "retained_by_importance_filter":
                obj[
                    "retained_by_importance_filter"
                ],

            "expected_tracked_frames":
                expected_frames,

            "trajectory_records":
                len(trajectory),

            "valid_geometry_frames":
                valid_frames,

            "invalid_record_count":
                invalid_records,

            "duplicate_frame_count":
                len(duplicate_frames),

            "frame_count_matches_metadata":
                valid_frames == expected_frames,

            "geometry_coverage_percent":
                valid_frames
                / total_scene_frames * 100,

            "mean_bbox_width":
                mean(
                    g["width"]
                    for g in geometries
                )
                if geometries else None,

            "mean_bbox_height":
                mean(
                    g["height"]
                    for g in geometries
                )
                if geometries else None,

            "mean_frame_area_percent":
                mean(
                    g["frame_area_percent"]
                    for g in geometries
                )
                if geometries else None,

            "geometry_status":
                geometry_status,

            "frames":
                frame_geometry
        }

        self.geometry_cache[
            cache_key
        ] = result

        return result


    # --------------------------------------
    # Analyze selected subjects
    # --------------------------------------

    def analyze_subjects(
        self,
        scene_id,
        selected_objects,
        aspect_ratio="9:16"
    ):

        start = time.perf_counter()

        scene = self.get_scene(
            scene_id
        )

        if aspect_ratio not in ASPECT_RATIOS:

            raise ValueError(
                "Unsupported aspect ratio."
            )

        if not selected_objects:

            raise ValueError(
                "No selected subjects."
            )

        if len(selected_objects) != len(
            set(selected_objects)
        ):

            raise ValueError(
                "Duplicate selected objects."
            )

        tracks = {}

        for object_id in selected_objects:

            track = self.extract_track_geometry(
                scene_id,
                object_id
            )

            if not track[
                "retained_by_importance_filter"
            ]:

                raise ValueError(
                    f"Ineligible object: {object_id}"
                )

            tracks[object_id] = track

        total_scene_frames = (
            scene["end_frame"]
            - scene["start_frame"]
        )

        frame_results = []

        complete_frames = 0
        partial_frames = 0
        missing_frames = 0

        feasible_frames = 0
        infeasible_frames = 0

        # ----------------------------------
        # Frame-wise geometry analysis
        # ----------------------------------

        for frame_id in range(
            scene["start_frame"],
            scene["end_frame"]
        ):

            visible_objects = {}

            for object_id, track in tracks.items():

                geometry = track["frames"].get(
                    frame_id
                )

                if geometry is not None:

                    visible_objects[
                        object_id
                    ] = geometry

            missing_objects = [

                object_id

                for object_id in selected_objects

                if object_id not in visible_objects
            ]

            visible_count = len(
                visible_objects
            )

            all_visible = (
                visible_count
                == len(selected_objects)
            )

            if all_visible:

                complete_frames += 1
                visibility_status = "complete"

            elif visible_count > 0:

                partial_frames += 1
                visibility_status = "partial"

            else:

                missing_frames += 1
                visibility_status = "missing"

            pairwise_relationships = []

            for object_a, object_b in combinations(
                visible_objects,
                2
            ):

                relationship = (
                    calculate_spatial_relationship(

                        visible_objects[object_a],

                        visible_objects[object_b],

                        self.frame_width,

                        self.frame_height
                    )
                )

                pairwise_relationships.append({

                    "object_a": object_a,

                    "object_b": object_b,

                    **relationship
                })

            enclosing_bbox = None
            enclosing_geometry = None
            feasibility = None

            if visible_objects:

                enclosing_bbox = (
                    calculate_enclosing_bbox([

                        geometry["bbox"]

                        for geometry in
                        visible_objects.values()
                    ])
                )

                enclosing_geometry = (
                    calculate_bbox_geometry(

                        enclosing_bbox,

                        self.frame_width,

                        self.frame_height
                    )
                )

            # Only evaluate the complete group
            if all_visible:

                feasibility = (
                    evaluate_crop_feasibility(

                        enclosing_bbox,

                        self.frame_width,

                        self.frame_height,

                        aspect_ratio
                    )
                )

                if feasibility[
                    "theoretically_feasible"
                ]:

                    feasible_frames += 1

                else:

                    infeasible_frames += 1

            frame_results.append({

                "frame_id":
                    frame_id,

                "visibility_status":
                    visibility_status,

                "visible_objects":
                    visible_objects,

                "missing_objects":
                    missing_objects,

                "visible_object_count":
                    visible_count,

                "all_subjects_visible":
                    all_visible,

                "enclosing_bbox":
                    enclosing_bbox,

                "enclosing_geometry":
                    enclosing_geometry,

                "pairwise_relationships":
                    pairwise_relationships,

                "crop_feasibility":
                    feasibility
            })

        # ----------------------------------
        # Aggregate spatial statistics
        # ----------------------------------

        complete_geometry = [

            item["enclosing_geometry"]

            for item in frame_results

            if item["all_subjects_visible"]
        ]

        track_summaries = []

        for track in tracks.values():

            track_summaries.append({

                key: value

                for key, value in track.items()

                if key != "frames"
            })

        all_tracks_valid = all(

            track["geometry_status"]
            == "available"

            for track in tracks.values()
        )

        if not all_tracks_valid:

            geometry_status = (
                "incomplete_evidence"
            )

        elif complete_frames == 0:

            geometry_status = (
                "no_joint_geometry"
            )

        else:

            geometry_status = "analyzed"

        return {

            "scene_id": scene_id,

            "selected_objects":
                list(selected_objects),

            "selected_subject_count":
                len(selected_objects),

            "aspect_ratio":
                aspect_ratio,

            "source_width":
                self.frame_width,

            "source_height":
                self.frame_height,

            "start_frame":
                scene["start_frame"],

            "end_frame":
                scene["end_frame"],

            "total_scene_frames":
                total_scene_frames,

            "complete_visibility_frames":
                complete_frames,

            "partial_visibility_frames":
                partial_frames,

            "missing_visibility_frames":
                missing_frames,

            "joint_visibility_percent":
                complete_frames
                / total_scene_frames * 100,

            "theoretically_feasible_frames":
                feasible_frames,

            "theoretically_infeasible_frames":
                infeasible_frames,

            "feasibility_on_complete_frames_percent":
                feasible_frames
                / complete_frames * 100
                if complete_frames else None,

            "feasible_scene_coverage_percent":
                feasible_frames
                / total_scene_frames * 100,

            "mean_enclosing_width":
                mean(
                    g["width"]
                    for g in complete_geometry
                )
                if complete_geometry else None,

            "maximum_enclosing_width":
                max(
                    g["width"]
                    for g in complete_geometry
                )
                if complete_geometry else None,

            "mean_enclosing_height":
                mean(
                    g["height"]
                    for g in complete_geometry
                )
                if complete_geometry else None,

            "maximum_enclosing_height":
                max(
                    g["height"]
                    for g in complete_geometry
                )
                if complete_geometry else None,

            "track_summaries":
                track_summaries,

            "geometry_status":
                geometry_status,

            "execution_feasibility":
                "pending",

            "new_llm_calls": 0,

            "new_vision_inference_calls": 0,

            "processing_seconds":
                time.perf_counter() - start,

            "frames":
                frame_results
        }


# ==========================================
# 10. OFFLINE GEOMETRY TESTS
# ==========================================

def run_offline_tests():

    results = []

    def record(name, passed):

        results.append({
            "test": name,
            "passed": bool(passed)
        })

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    width = 1920
    height = 1140

    bbox_a = [100, 100, 300, 500]

    bbox_b = [200, 100, 400, 500]

    bbox_c = [500, 100, 700, 500]

    geometry_a = calculate_bbox_geometry(
        bbox_a,
        width,
        height
    )

    geometry_b = calculate_bbox_geometry(
        bbox_b,
        width,
        height
    )

    record(
        "valid_bbox",
        validate_bbox(
            bbox_a,
            width,
            height
        )
    )

    record(
        "bbox_width",
        geometry_a["width"] == 200
    )

    record(
        "bbox_height",
        geometry_a["height"] == 400
    )

    record(
        "bbox_area",
        geometry_a["area"] == 80000
    )

    record(
        "bbox_center",
        geometry_a["center"] == [200, 300]
    )

    record(
        "normalized_area",
        math.isclose(
            geometry_a["normalized_area"],
            80000 / (1920 * 1140)
        )
    )

    record(
        "identical_bbox_iou",
        calculate_iou(
            bbox_a,
            bbox_a
        ) == 1
    )

    record(
        "non_overlapping_iou",
        calculate_iou(
            bbox_a,
            bbox_c
        ) == 0
    )

    record(
        "partial_overlap_iou",
        math.isclose(
            calculate_iou(
                bbox_a,
                bbox_b
            ),
            1 / 3
        )
    )

    record(
        "intersection_area",
        calculate_intersection_area(
            bbox_a,
            bbox_b
        ) == 40000
    )

    record(
        "enclosing_bbox",
        calculate_enclosing_bbox(
            [bbox_a, bbox_c]
        ) == [100, 100, 700, 500]
    )

    relationship = (
        calculate_spatial_relationship(
            geometry_a,
            geometry_b,
            width,
            height
        )
    )

    record(
        "center_distance",
        relationship["center_distance"]
        == 100
    )

    record(
        "overlapping_bbox_gap",
        relationship["minimum_bbox_distance"]
        == 0
    )

    geometry_c = calculate_bbox_geometry(
        bbox_c,
        width,
        height
    )

    separated = (
        calculate_spatial_relationship(
            geometry_a,
            geometry_c,
            width,
            height
        )
    )

    record(
        "separated_bbox_gap",
        separated["horizontal_bbox_gap"]
        == 200
    )

    expected_crops = {

        "9:16": (641.25, 1140),

        "16:9": (1920, 1080),

        "1:1": (1140, 1140),

        "4:5": (912, 1140)
    }

    for ratio, expected in expected_crops.items():

        crop = calculate_max_crop(
            width,
            height,
            ratio
        )

        record(

            f"maximum_crop_{ratio}",

            math.isclose(
                crop["maximum_crop_width"],
                expected[0]
            )

            and math.isclose(
                crop["maximum_crop_height"],
                expected[1]
            )
        )

    feasible = evaluate_crop_feasibility(
        [100, 100, 700, 700],
        width,
        height,
        "9:16"
    )

    record(
        "feasible_portrait_crop",
        feasible["theoretically_feasible"]
    )

    infeasible = evaluate_crop_feasibility(
        [100, 100, 1000, 700],
        width,
        height,
        "9:16"
    )

    record(
        "infeasible_portrait_crop",
        not infeasible[
            "theoretically_feasible"
        ]
    )

    record(
        "horizontal_overflow",
        math.isclose(
            infeasible[
                "horizontal_overflow_pixels"
            ],
            258.75
        )
    )

    invalid_boxes = {

        "negative_coordinate":
            [-10, 100, 300, 500],

        "outside_frame":
            [100, 100, 2000, 500],

        "zero_width":
            [100, 100, 100, 500],

        "zero_height":
            [100, 100, 300, 100],

        "reversed_coordinates":
            [300, 500, 100, 100],

        "nan_coordinate":
            [float("nan"), 100, 300, 500],

        "infinite_coordinate":
            [100, 100, float("inf"), 500],

        "boolean_coordinate":
            [True, 100, 300, 500],

        "incorrect_bbox_length":
            [100, 200, 300]
    }

    for name, bbox in invalid_boxes.items():

        record(
            name,
            not validate_bbox(
                bbox,
                width,
                height
            )
        )

    return results


# ==========================================
# 11. VALIDATE REAL GEOMETRY RESULTS
# ==========================================

def validate_analysis(result):

    total = result["total_scene_frames"]

    complete = result[
        "complete_visibility_frames"
    ]

    partial = result[
        "partial_visibility_frames"
    ]

    missing = result[
        "missing_visibility_frames"
    ]

    feasible = result[
        "theoretically_feasible_frames"
    ]

    infeasible = result[
        "theoretically_infeasible_frames"
    ]

    frames = result["frames"]

    selected = set(
        result["selected_objects"]
    )

    checks = {

        "frame_count_matches":
            len(frames) == total,

        "frame_sequence_correct":
            [
                item["frame_id"]
                for item in frames
            ]
            == list(range(
                result["start_frame"],
                result["end_frame"]
            )),

        "visibility_counts_consistent":
            complete + partial + missing
            == total,

        "feasibility_counts_consistent":
            feasible + infeasible
            == complete,

        "complete_frames_recount":
            sum(
                item["all_subjects_visible"]
                for item in frames
            ) == complete,

        "partial_frames_recount":
            sum(
                item["visibility_status"]
                == "partial"
                for item in frames
            ) == partial,

        "missing_frames_recount":
            sum(
                item["visibility_status"]
                == "missing"
                for item in frames
            ) == missing,

        "feasible_frames_recount":
            sum(
                item["crop_feasibility"] is not None

                and item["crop_feasibility"][
                    "theoretically_feasible"
                ]

                for item in frames
            ) == feasible,

        "valid_track_geometry":
            all(
                track["geometry_status"]
                == "available"

                for track in result[
                    "track_summaries"
                ]
            ),

        "joint_visibility_range":
            0 <= result[
                "joint_visibility_percent"
            ] <= 100,

        "feasible_coverage_range":
            0 <= result[
                "feasible_scene_coverage_percent"
            ] <= 100,

        "execution_not_prematurely_verified":
            result["execution_feasibility"]
            == "pending",

        "no_new_inference":
            result["new_llm_calls"] == 0
            and result[
                "new_vision_inference_calls"
            ] == 0
    }

    frame_checks = []

    for item in frames:

        visible = set(
            item["visible_objects"]
        )

        missing_ids = set(
            item["missing_objects"]
        )

        enclosing = item[
            "enclosing_bbox"
        ]

        geometry_valid = all(

            validate_bbox(

                geometry["bbox"],

                result["source_width"],

                result["source_height"]
            )

            for geometry in item[
                "visible_objects"
            ].values()
        )

        enclosing_valid = True

        if enclosing is not None:

            enclosing_valid = all(

                enclosing[0] <= bbox[0]

                and enclosing[1] <= bbox[1]

                and enclosing[2] >= bbox[2]

                and enclosing[3] >= bbox[3]

                for bbox in [

                    geometry["bbox"]

                    for geometry in item[
                        "visible_objects"
                    ].values()
                ]
            )

        pair_count = len(visible)

        expected_pairs = (
            pair_count * (pair_count - 1)
            // 2
        )

        current_checks = {

            "subject_partition_correct":
                visible | missing_ids == selected
                and not visible & missing_ids,

            "visible_count_correct":
                item["visible_object_count"]
                == len(visible),

            "complete_visibility_correct":
                item["all_subjects_visible"]
                == (visible == selected),

            "geometry_valid":
                geometry_valid,

            "enclosing_bbox_valid":
                enclosing_valid,

            "pair_count_correct":
                len(
                    item["pairwise_relationships"]
                ) == expected_pairs,

            "iou_range_valid":
                all(

                    0 <= pair["iou"] <= 1

                    for pair in item[
                        "pairwise_relationships"
                    ]
                ),

            "feasibility_only_for_complete_group":
                (
                    item["crop_feasibility"]
                    is not None
                )
                == item["all_subjects_visible"]
        }

        frame_checks.append({

            "frame_id":
                item["frame_id"],

            "checks":
                current_checks,

            "passed":
                all(current_checks.values())
        })

    total_checks = (

        len(checks)

        + sum(
            len(item["checks"])
            for item in frame_checks
        )
    )

    passed_checks = (

        sum(checks.values())

        + sum(
            sum(item["checks"].values())
            for item in frame_checks
        )
    )

    return {

        "checks": checks,

        "frame_checks": frame_checks,

        "total_checks": total_checks,

        "passed_checks": passed_checks,

        "passed":
            total_checks == passed_checks
    }


# ==========================================
# 12. REAL VIDEO BENCHMARK
# ==========================================

def run_real_benchmark(analyzer):

    # Previously selected subjects from Phase 9.6
    single_subject_cases = {

        1: ["S1_ID2"],

        2: ["S2_ID1"],

        3: ["S3_ID1"],

        4: ["S4_ID1"],

        5: ["S5_ID1"],

        6: ["S6_ID1"],

        7: ["S7_ID2"]
    }

    multiple_subject_cases = {

        5: ["S5_ID1", "S5_ID5"],

        7: ["S7_ID2", "S7_ID3"]
    }

    cases = []

    for scene_id, object_ids in (
        single_subject_cases.items()
    ):

        cases.append({

            "case_type": "single_subject",

            "scene_id": scene_id,

            "selected_objects": object_ids
        })

    for scene_id, object_ids in (
        multiple_subject_cases.items()
    ):

        cases.append({

            "case_type": "multiple_subjects",

            "scene_id": scene_id,

            "selected_objects": object_ids
        })

    cases.append({

        "case_type": "bench",

        "scene_id": 5,

        "selected_objects": ["S5_ID3"]
    })

    results = []

    for ratio in ASPECT_RATIOS:

        print(f"\nASPECT RATIO: {ratio}")

        print("-" * 65)

        for case in cases:

            result = analyzer.analyze_subjects(

                case["scene_id"],

                case["selected_objects"],

                ratio
            )

            validation = validate_analysis(
                result
            )

            record = {

                "case_type":
                    case["case_type"],

                "scene_id":
                    case["scene_id"],

                "aspect_ratio":
                    ratio,

                "selected_objects":
                    case["selected_objects"],

                "analysis":
                    result,

                "validation":
                    validation,

                "passed":
                    validation["passed"]
            }

            results.append(record)

            print(

                f"Scene {case['scene_id']} | "

                f"{case['case_type']} | "

                f"Visible: "
                f"{result['complete_visibility_frames']}"
                f"/{result['total_scene_frames']} | "

                f"Feasible: "
                f"{result['theoretically_feasible_frames']}"
                f"/{result['complete_visibility_frames']} | "

                f"{'PASS' if record['passed'] else 'FAIL'}"
            )

    return results


# ==========================================
# 13. CROSS-ASPECT-RATIO VALIDATION
# ==========================================

def validate_cross_ratio(results):

    grouped = {}

    for record in results:

        key = (

            record["scene_id"],

            tuple(
                record["selected_objects"]
            )
        )

        grouped.setdefault(
            key,
            []
        ).append(record)

    checks = []

    for key, records in grouped.items():

        baseline = records[0][
            "analysis"
        ]

        visibility_consistent = all(

            item["analysis"][
                "complete_visibility_frames"
            ]
            == baseline[
                "complete_visibility_frames"
            ]

            and item["analysis"][
                "partial_visibility_frames"
            ]
            == baseline[
                "partial_visibility_frames"
            ]

            and item["analysis"][
                "missing_visibility_frames"
            ]
            == baseline[
                "missing_visibility_frames"
            ]

            for item in records
        )

        geometry_consistent = all(

            [

                frame["enclosing_bbox"]

                for frame in item[
                    "analysis"
                ]["frames"]
            ]

            == [

                frame["enclosing_bbox"]

                for frame in baseline[
                    "frames"
                ]
            ]

            for item in records
        )

        current_checks = {

            "all_four_ratios_present":
                {
                    item["aspect_ratio"]
                    for item in records
                }
                == set(ASPECT_RATIOS),

            "visibility_ratio_independent":
                visibility_consistent,

            "source_geometry_ratio_independent":
                geometry_consistent
        }

        checks.append({

            "scene_id": key[0],

            "selected_objects":
                list(key[1]),

            "checks":
                current_checks,

            "passed":
                all(current_checks.values())
        })

    return checks


# ==========================================
# 14. MAIN
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 65)

    print("SUBJECT GEOMETRY ANALYSIS")

    print("=" * 65)

    offline_results = run_offline_tests()

    if not all(
        item["passed"]
        for item in offline_results
    ):

        raise RuntimeError(
            "Offline geometry tests failed."
        )

    analyzer = SubjectGeometryAnalyzer()

    print("\nSOURCE VIDEO")

    print(
        f"Resolution: "
        f"{analyzer.frame_width} x "
        f"{analyzer.frame_height}"
    )

    print(
        f"Total scenes: "
        f"{len(analyzer.scenes)}"
    )

    real_results = run_real_benchmark(
        analyzer
    )

    cross_ratio_checks = (
        validate_cross_ratio(
            real_results
        )
    )

    total_validation_checks = sum(

        item["validation"]["total_checks"]

        for item in real_results
    )

    passed_validation_checks = sum(

        item["validation"]["passed_checks"]

        for item in real_results
    )

    total_cross_checks = sum(

        len(item["checks"])

        for item in cross_ratio_checks
    )

    passed_cross_checks = sum(

        sum(item["checks"].values())

        for item in cross_ratio_checks
    )

    aspect_ratio_summaries = {}

    for ratio in ASPECT_RATIOS:

        records = [

            item["analysis"]

            for item in real_results

            if item["aspect_ratio"] == ratio
        ]

        complete = sum(

            item["complete_visibility_frames"]

            for item in records
        )

        feasible = sum(

            item["theoretically_feasible_frames"]

            for item in records
        )

        aspect_ratio_summaries[ratio] = {

            "experiments":
                len(records),

            "complete_visibility_frame_instances":
                complete,

            "feasible_frame_instances":
                feasible,

            "infeasible_frame_instances":
                complete - feasible,

            "feasibility_percent":
                feasible / complete * 100
                if complete else None
        }

    all_passed = (

        all(
            item["passed"]
            for item in offline_results
        )

        and all(
            item["passed"]
            for item in real_results
        )

        and all(
            item["passed"]
            for item in cross_ratio_checks
        )
    )

    summary = {

        "offline_tests":
            len(offline_results),

        "passed_offline_tests":
            sum(
                item["passed"]
                for item in offline_results
            ),

        "real_geometry_experiments":
            len(real_results),

        "passed_real_experiments":
            sum(
                item["passed"]
                for item in real_results
            ),

        "total_validation_checks":
            total_validation_checks,

        "passed_validation_checks":
            passed_validation_checks,

        "cross_ratio_checks":
            total_cross_checks,

        "passed_cross_ratio_checks":
            passed_cross_checks,

        "unique_tracks_analyzed":
            len(analyzer.geometry_cache),

        "average_analysis_ms":
            mean(

                item["analysis"][
                    "processing_seconds"
                ] * 1000

                for item in real_results
            ),

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "geometry_analysis_passed":
            all_passed,

        "execution_verified": False,

        "total_benchmark_seconds":
            time.perf_counter() - start
    }

    report = {

        "schema_version": "1.0",

        "phase": "9.7.2",

        "summary": summary,

        "video_info":
            analyzer.video_info,

        "aspect_ratio_summaries":
            aspect_ratio_summaries,

        "offline_tests":
            offline_results,

        "cross_ratio_validation":
            cross_ratio_checks,

        "real_geometry_results":
            real_results,

        "limitations": [

            "Bounding boxes are cached model predictions.",

            "Crop feasibility uses continuous dimensions.",

            "Subject padding is not included.",

            "Missing observations are not interpolated.",

            "Partial groups are not treated as fully visible.",

            "Camera motion constraints are not evaluated.",

            "Ground-truth bounding boxes are unavailable.",

            "Rendering feasibility remains unverified."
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

    print("GEOMETRY BENCHMARK SUMMARY")

    print("=" * 65)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nASPECT RATIO FEASIBILITY")

    print(
        json.dumps(
            aspect_ratio_summaries,
            indent=4
        )
    )

    print(
        f"\nReport saved: {REPORT_PATH}"
    )

    if not all_passed:

        raise SystemExit(1)

    return report


if __name__ == "__main__":

    main()