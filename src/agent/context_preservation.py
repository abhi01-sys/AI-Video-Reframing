import json
import math
import time

from pathlib import Path
from collections import Counter
from statistics import mean


# ==========================================
# 1. CONFIGURATION
# ==========================================

METADATA_PATH = Path(
    "output/semantic_metadata/unified_scene_metadata.json"
)

TRAJECTORY_PATH = Path(
    "output/final_camera_trajectories.json"
)

REPORT_PATH = Path(
    "output/context_preservation_test.json"
)

WEIGHTS = {
    "visual_importance": 0.50,
    "spatial_proximity": 0.30,
    "tracking_coverage": 0.20
}

EPSILON = 1e-9

HIGH_CONTEXT_THRESHOLD = 0.60
LOW_RETENTION_THRESHOLD = 0.50


# ==========================================
# 2. BASIC GEOMETRY
# ==========================================

def clamp(value, lower=0.0, upper=1.0):

    return max(lower, min(value, upper))


def bbox_area(bbox):

    return (
        max(0, bbox[2] - bbox[0])
        * max(0, bbox[3] - bbox[1])
    )


def valid_bbox(bbox, width, height):

    if not isinstance(bbox, (list, tuple)):
        return False

    if len(bbox) != 4:
        return False

    if not all(
        type(v) in (int, float)
        and math.isfinite(v)
        for v in bbox
    ):
        return False

    x1, y1, x2, y2 = bbox

    return (
        0 <= x1 < x2 <= width
        and 0 <= y1 < y2 <= height
    )


def bbox_center(bbox):

    return [
        (bbox[0] + bbox[2]) / 2,
        (bbox[1] + bbox[3]) / 2
    ]


def intersect_bbox(a, b):

    intersection = [
        max(a[0], b[0]),
        max(a[1], b[1]),
        min(a[2], b[2]),
        min(a[3], b[3])
    ]

    if bbox_area(intersection) <= 0:
        return None

    return intersection


# ==========================================
# 3. UNION AREA CALCULATION
# ==========================================

def calculate_union_area(rectangles):

    if not rectangles:
        return 0.0

    x_coordinates = sorted({
        x

        for rect in rectangles

        for x in (rect[0], rect[2])
    })

    total_area = 0.0

    for left, right in zip(
        x_coordinates,
        x_coordinates[1:]
    ):

        intervals = []

        for rect in rectangles:

            if rect[0] < right and rect[2] > left:

                intervals.append(
                    (rect[1], rect[3])
                )

        if not intervals:
            continue

        intervals.sort()

        start, end = intervals[0]

        covered_height = 0.0

        for y1, y2 in intervals[1:]:

            if y1 <= end:

                end = max(end, y2)

            else:

                covered_height += end - start

                start, end = y1, y2

        covered_height += end - start

        total_area += (
            (right - left) * covered_height
        )

    return total_area


# ==========================================
# 4. CONTEXT RETENTION
# ==========================================

def calculate_retention(bbox, crop_regions):

    area = bbox_area(bbox)

    if area <= 0:
        raise ValueError("Invalid context bbox.")

    intersections = []

    for crop in crop_regions:

        intersection = intersect_bbox(
            bbox, crop
        )

        if intersection is not None:

            intersections.append(intersection)

    retained_area = calculate_union_area(
        intersections
    )

    return clamp(retained_area / area)


def calculate_spatial_proximity(
    context_bbox,
    subject_bboxes,
    width,
    height
):

    if not subject_bboxes:
        return None

    context_center = bbox_center(context_bbox)

    distances = []

    for bbox in subject_bboxes:

        center = bbox_center(bbox)

        distance = math.hypot(
            context_center[0] - center[0],
            context_center[1] - center[1]
        )

        distances.append(distance)

    diagonal = math.hypot(width, height)

    return clamp(
        1 - min(distances) / diagonal
    )


# ==========================================
# 5. CONTEXT IMPORTANCE
# ==========================================

def calculate_context_importance(
    visual_importance,
    proximity,
    tracking_coverage
):

    features = {
        "visual_importance": visual_importance,

        "spatial_proximity": proximity,

        "tracking_coverage": tracking_coverage
    }

    available = {
        key: clamp(value)

        for key, value in features.items()

        if value is not None
    }

    if not available:
        return None

    total_weight = sum(
        WEIGHTS[key]
        for key in available
    )

    # Redistribute weights when a feature
    # is unavailable.

    effective_weights = {
        key: WEIGHTS[key] / total_weight
        for key in available
    }

    score = sum(
        available[key] * effective_weights[key]
        for key in available
    )

    return {
        "features": available,

        "effective_weights": effective_weights,

        "context_importance": score
    }


def weighted_retention(objects):

    total_weight = sum(
        obj["context_importance"]
        for obj in objects
    )

    if total_weight <= EPSILON:
        return None

    return sum(
        obj["context_importance"]
        * obj["retention_ratio"]

        for obj in objects

    ) / total_weight


# ==========================================
# 6. CONTEXT CANDIDATE EXTRACTION
# ==========================================

class ContextPreservationEngine:

    def __init__(
        self,
        metadata_path=METADATA_PATH
    ):

        metadata = json.loads(
            Path(metadata_path).read_text(
                encoding="utf-8-sig"
            )
        )

        self.video_info = metadata["video_info"]

        self.width = self.video_info["width"]
        self.height = self.video_info["height"]

        self.scenes = {
            scene["scene_id"]: scene
            for scene in metadata["scenes"]
        }

        self.track_cache = {}


    def extract_candidates(
        self,
        scene_id,
        selected_objects
    ):

        scene = self.scenes[scene_id]

        total_frames = (
            scene["end_frame"]
            - scene["start_frame"]
        )

        if total_frames <= 0:
            raise ValueError("Invalid scene duration.")

        candidates = []

        for obj in scene["persistent_objects"]:

            object_id = obj["object_id"]

            # Selected subjects are evaluated
            # separately from context objects.

            if object_id in selected_objects:
                continue

            if not obj[
                "retained_by_importance_filter"
            ]:
                continue

            cache_key = (scene_id, object_id)

            if cache_key not in self.track_cache:

                positions = {}

                for record in obj["trajectory"]:

                    frame_id = record["frame_id"]

                    bbox = record["bbox"]

                    if not (
                        scene["start_frame"]
                        <= frame_id
                        < scene["end_frame"]
                    ):
                        raise ValueError(
                            "Context frame outside scene."
                        )

                    if frame_id in positions:

                        raise ValueError(
                            "Duplicate context frame."
                        )

                    if not valid_bbox(
                        bbox,
                        self.width,
                        self.height
                    ):

                        raise ValueError(
                            f"Invalid context geometry: "
                            f"{object_id}"
                        )

                    positions[frame_id] = bbox

                self.track_cache[cache_key] = positions

            positions = self.track_cache[cache_key]

            candidates.append({
                "object_id": object_id,

                "label": obj["label"],

                "visual_importance":
                    obj["visual_importance"],

                "tracked_frames":
                    len(positions),

                "tracking_coverage": clamp(
                    len(positions) / total_frames
                ),

                "positions": positions
            })

        return candidates


    # ======================================
    # 7. FRAME-LEVEL CONTEXT ANALYSIS
    # ======================================

    def analyze_frame(
        self,
        frame,
        candidates
    ):

        frame_id = frame["frame_id"]

        result = {
            "frame_id": frame_id,

            "layout": frame["layout"],

            "context_status": None,

            "visible_context_objects": 0,

            "weighted_context_retention": None,

            "weighted_context_loss": None,

            "high_importance_context_loss": False,

            "context_objects": []
        }

        if frame["layout"] == "none":

            result["context_status"] = (
                "missing_subject_geometry"
            )

            return result

        crop_regions = [
            viewport["crop_bbox"]
            for viewport in frame["viewports"]
        ]

        if not crop_regions:
            raise ValueError(
                "Active layout has no viewports."
            )

        for crop in crop_regions:

            if not valid_bbox(
                crop, self.width, self.height
            ):
                raise ValueError(
                    "Invalid source viewport."
                )

        subject_bboxes = []

        for object_id in frame["selected_objects"]:

            bbox = frame["subject_bboxes"].get(
                object_id
            )

            if not valid_bbox(
                bbox, self.width, self.height
            ):
                raise ValueError(
                    "Invalid selected subject geometry."
                )

            subject_bboxes.append(bbox)

        for candidate in candidates:

            bbox = candidate["positions"].get(
                frame_id
            )

            # No observed bbox means no evidence.
            # Do not treat it as zero retention.

            if bbox is None:
                continue

            proximity = calculate_spatial_proximity(
                bbox,
                subject_bboxes,
                self.width,
                self.height
            )

            importance = calculate_context_importance(
                candidate["visual_importance"],
                proximity,
                candidate["tracking_coverage"]
            )

            if importance is None:
                continue

            score = importance[
                "context_importance"
            ]

            retention = calculate_retention(
                bbox,
                crop_regions
            )

            if retention >= 1 - EPSILON:

                retention_status = "fully_preserved"

            elif retention <= EPSILON:

                retention_status = "excluded"

            else:

                retention_status = "partially_preserved"

            important_loss = (
                score >= HIGH_CONTEXT_THRESHOLD

                and

                retention < LOW_RETENTION_THRESHOLD
            )

            result["context_objects"].append({
                "object_id":
                    candidate["object_id"],

                "label": candidate["label"],

                "bbox": bbox,

                "importance_features":
                    importance["features"],

                "effective_weights":
                    importance["effective_weights"],

                "context_importance": score,

                "retention_ratio": retention,

                "context_loss": 1 - retention,

                "retention_status":
                    retention_status,

                "high_importance_loss":
                    important_loss
            })

        objects = result["context_objects"]

        result["visible_context_objects"] = (
            len(objects)
        )

        if not objects:

            result["context_status"] = (
                "no_visible_context_evidence"
            )

            return result

        retention = weighted_retention(objects)

        if retention is None:

            result["context_status"] = (
                "insufficient_importance_evidence"
            )

            return result

        result["context_status"] = "analyzed"

        result["weighted_context_retention"] = (
            retention
        )

        result["weighted_context_loss"] = (
            1 - retention
        )

        result["high_importance_context_loss"] = any(
            obj["high_importance_loss"]
            for obj in objects
        )

        return result


    # ======================================
    # 8. SCENE-LEVEL ANALYSIS
    # ======================================

    def analyze_trajectory(self, trajectory):

        start = time.perf_counter()

        if not trajectory["passed"]:

            raise ValueError(
                "Upstream trajectory failed."
            )

        if (
            trajectory["source_width"] != self.width

            or

            trajectory["source_height"] != self.height
        ):

            raise ValueError(
                "Source resolution mismatch."
            )

        scene_id = trajectory["scene_id"]

        selected = trajectory["selected_objects"]

        candidates = self.extract_candidates(
            scene_id,
            selected
        )

        frames = [
            self.analyze_frame(frame, candidates)

            for frame in trajectory["frames"]
        ]

        analyzed = [
            frame for frame in frames

            if frame["context_status"] == "analyzed"
        ]

        observations = [
            obj

            for frame in analyzed

            for obj in frame["context_objects"]
        ]

        retention = weighted_retention(
            observations
        )

        status_counts = Counter(
            frame["context_status"]
            for frame in frames
        )

        object_status_counts = Counter(
            obj["retention_status"]
            for obj in observations
        )

        result = {
            "scene_id": scene_id,

            "selected_objects": selected,

            "aspect_ratio":
                trajectory["aspect_ratio"],

            "planning_mode":
                trajectory["planning_mode"],

            "total_frames": len(frames),

            "context_candidate_count":
                len(candidates),

            "context_candidates": [
                {
                    key: value

                    for key, value in obj.items()

                    if key != "positions"
                }

                for obj in candidates
            ],

            "analyzed_context_frames":
                len(analyzed),

            "context_observations":
                len(observations),

            "weighted_context_retention":
                retention,

            "weighted_context_loss": (
                1 - retention

                if retention is not None

                else None
            ),

            "high_importance_loss_frames": sum(
                frame["high_importance_context_loss"]

                for frame in analyzed
            ),

            "frame_status_distribution":
                dict(status_counts),

            "object_retention_distribution":
                dict(object_status_counts),

            "context_weight_sum": sum(
                obj["context_importance"]
                for obj in observations
            ),

            "weighted_retention_sum": sum(
                obj["context_importance"]
                * obj["retention_ratio"]

                for obj in observations
            ),

            "camera_modified": False,

            "effects_applied": False,

            "execution_verified": False,

            "frames": frames
        }

        result["validation"] = validate_analysis(
            result, trajectory
        )

        result["passed"] = result[
            "validation"
        ]["passed"]

        result["processing_seconds"] = (
            time.perf_counter() - start
        )

        return result


# ==========================================
# 9. VALIDATION
# ==========================================

def validate_analysis(result, trajectory):

    errors = []

    total_checks = 0
    passed_checks = 0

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

    selected = set(result["selected_objects"])

    candidate_ids = {
        obj["object_id"]

        for obj in result["context_candidates"]
    }

    check(
        not selected.intersection(candidate_ids),
        "selected_subjects_excluded"
    )

    check(
        len(result["frames"])
        == len(trajectory["frames"]),
        "frame_count_preserved"
    )

    for frame, source in zip(
        result["frames"],
        trajectory["frames"]
    ):

        frame_id = frame["frame_id"]

        check(
            frame_id == source["frame_id"],
            "frame_identity_preserved",
            frame_id
        )

        check(
            frame["layout"] == source["layout"],
            "layout_preserved",
            frame_id
        )

        retention = frame[
            "weighted_context_retention"
        ]

        if frame["context_status"] != "analyzed":

            check(
                retention is None,
                "missing_evidence_not_scored",
                frame_id
            )

            continue

        check(
            retention is not None
            and 0 <= retention <= 1,
            "valid_weighted_retention",
            frame_id
        )

        check(
            math.isclose(
                retention
                + frame["weighted_context_loss"],
                1.0,
                abs_tol=EPSILON
            ),
            "retention_loss_consistency",
            frame_id
        )

        check(
            math.isclose(
                retention,
                weighted_retention(
                    frame["context_objects"]
                ),
                abs_tol=EPSILON
            ),
            "weighted_score_consistency",
            frame_id
        )

        for obj in frame["context_objects"]:

            check(
                obj["object_id"] in candidate_ids,
                "known_context_object",
                frame_id
            )

            check(
                obj["object_id"] not in selected,
                "not_selected_subject",
                frame_id
            )

            check(
                0 <= obj["context_importance"] <= 1,
                "importance_range",
                frame_id
            )

            check(
                0 <= obj["retention_ratio"] <= 1,
                "retention_range",
                frame_id
            )

            check(
                math.isclose(
                    obj["retention_ratio"]
                    + obj["context_loss"],
                    1.0,
                    abs_tol=EPSILON
                ),
                "object_loss_consistency",
                frame_id
            )

            if source["layout"] == "fit_with_blur":

                check(
                    math.isclose(
                        obj["retention_ratio"],
                        1.0,
                        abs_tol=EPSILON
                    ),
                    "full_source_context_retention",
                    frame_id
                )

    check(
        result["camera_modified"] is False,
        "camera_not_modified"
    )

    check(
        result["effects_applied"] is False,
        "effects_not_applied"
    )

    return {
        "total_checks": total_checks,

        "passed_checks": passed_checks,

        "errors": errors,

        "passed": not errors
    }


# ==========================================
# 10. OFFLINE TESTS
# ==========================================

def run_offline_tests():

    bbox = [0, 0, 100, 100]

    tests = {
        "bbox_area":
            bbox_area(bbox) == 10000,

        "bbox_center":
            bbox_center(bbox) == [50, 50],

        "valid_bbox":
            valid_bbox(bbox, 100, 100),

        "invalid_bbox":
            not valid_bbox(
                [-1, 0, 100, 100],
                100, 100
            ),

        "full_retention":
            calculate_retention(
                bbox, [bbox]
            ) == 1.0,

        "half_retention":
            calculate_retention(
                bbox,
                [[0, 0, 50, 100]]
            ) == 0.5,

        "zero_retention":
            calculate_retention(
                bbox,
                [[200, 200, 300, 300]]
            ) == 0.0,

        "empty_crop_regions":
            calculate_retention(
                bbox, []
            ) == 0.0,

        "duplicate_crop_not_double_counted":
            calculate_retention(
                bbox,
                [
                    [0, 0, 50, 100],
                    [0, 0, 50, 100]
                ]
            ) == 0.5,

        "overlapping_crop_union":
            calculate_retention(
                bbox,
                [
                    [0, 0, 60, 100],
                    [40, 0, 80, 100]
                ]
            ) == 0.8,

        "disjoint_crop_union":
            calculate_retention(
                bbox,
                [
                    [0, 0, 20, 100],
                    [80, 0, 100, 100]
                ]
            ) == 0.4,

        "union_area":
            calculate_union_area([
                [0, 0, 10, 10],
                [5, 0, 15, 10]
            ]) == 150,

        "empty_union":
            calculate_union_area([]) == 0,

        "identical_center_proximity":
            calculate_spatial_proximity(
                bbox,
                [bbox],
                100, 100
            ) == 1.0,

        "missing_subject_proximity":
            calculate_spatial_proximity(
                bbox, [], 100, 100
            ) is None,

        "maximum_importance":
            math.isclose(
                calculate_context_importance(
                    1, 1, 1
                )["context_importance"],
                1.0
            ),

        "weighted_importance":
            math.isclose(
                calculate_context_importance(
                    0.8, 0.6, 0.5
                )["context_importance"],
                0.68
            ),

        "missing_feature_redistribution":
            math.isclose(
                calculate_context_importance(
                    None, 1, 1
                )["context_importance"],
                1.0
            ),

        "missing_all_features":
            calculate_context_importance(
                None, None, None
            ) is None,

        "empty_context":
            weighted_retention([]) is None,

        "weighted_retention":
            math.isclose(
                weighted_retention([
                    {
                        "context_importance": 0.8,
                        "retention_ratio": 1.0
                    },
                    {
                        "context_importance": 0.2,
                        "retention_ratio": 0.0
                    }
                ]),
                0.8
            )
    }

    for name, passed in tests.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    return tests


# ==========================================
# 11. AGGREGATE RESULTS
# ==========================================

def aggregate_results(results):

    weight_sum = sum(
        r["context_weight_sum"]
        for r in results
    )

    retained_sum = sum(
        r["weighted_retention_sum"]
        for r in results
    )

    retention = (
        retained_sum / weight_sum

        if weight_sum > EPSILON

        else None
    )

    total_frames = sum(
        r["total_frames"]
        for r in results
    )

    analyzed_frames = sum(
        r["analyzed_context_frames"]
        for r in results
    )

    return {
        "experiments": len(results),

        "total_frame_instances": total_frames,

        "analyzed_context_frames":
            analyzed_frames,

        "context_evidence_coverage_percent": (
            100 * analyzed_frames / total_frames

            if total_frames else None
        ),

        "context_observations": sum(
            r["context_observations"]
            for r in results
        ),

        "weighted_context_retention_percent": (
            retention * 100

            if retention is not None

            else None
        ),

        "weighted_context_loss_percent": (
            (1 - retention) * 100

            if retention is not None

            else None
        ),

        "high_importance_loss_frames": sum(
            r["high_importance_loss_frames"]
            for r in results
        )
    }


# ==========================================
# 12. MAIN BENCHMARK
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 65)
    print("CONTEXT PRESERVATION ARCHITECTURE")
    print("=" * 65)

    tests = run_offline_tests()

    if not all(tests.values()):

        raise RuntimeError(
            "Offline context tests failed."
        )

    source = json.loads(
        TRAJECTORY_PATH.read_text(
            encoding="utf-8-sig"
        )
    )

    if source["phase"] != "9.7.6.4":

        raise ValueError(
            "Unexpected camera trajectory phase."
        )

    trajectories = source["trajectories"]

    if not trajectories:

        raise ValueError(
            "No camera trajectories available."
        )

    if len(trajectories) != source["trajectory_count"]:

        raise ValueError(
            "Trajectory count mismatch."
        )

    engine = ContextPreservationEngine()

    results = []

    for trajectory in trajectories:

        result = engine.analyze_trajectory(
            trajectory
        )

        results.append(result)

        retention = result[
            "weighted_context_retention"
        ]

        retention_text = (
            f"{retention * 100:.2f}%"

            if retention is not None

            else "N/A"
        )

        print(
            f"Scene {result['scene_id']} | "
            f"{result['aspect_ratio']} | "
            f"{result['planning_mode']} | "
            f"Candidates: "
            f"{result['context_candidate_count']} | "
            f"Context retention: "
            f"{retention_text} | "
            f"{'PASS' if result['passed'] else 'FAIL'}"
        )

    ratio_summaries = {}

    for ratio in sorted({
        r["aspect_ratio"]
        for r in results
    }):

        ratio_summaries[ratio] = aggregate_results([
            r for r in results
            if r["aspect_ratio"] == ratio
        ])

    mode_summaries = {}

    for mode in sorted({
        r["planning_mode"]
        for r in results
    }):

        mode_summaries[mode] = aggregate_results([
            r for r in results
            if r["planning_mode"] == mode
        ])

    passed = all(
        r["passed"] for r in results
    )

    summary = {
        "offline_tests": len(tests),

        "passed_offline_tests":
            sum(tests.values()),

        "real_experiments": len(results),

        "passed_real_experiments": sum(
            r["passed"] for r in results
        ),

        "total_validation_checks": sum(
            r["validation"]["total_checks"]
            for r in results
        ),

        "passed_validation_checks": sum(
            r["validation"]["passed_checks"]
            for r in results
        ),

        **aggregate_results(results),

        "average_processing_ms": mean([
            r["processing_seconds"] * 1000
            for r in results
        ]),

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "context_preservation_analysis_passed":
            passed,

        "camera_modified": False,

        "effects_applied": False,

        "execution_verified": False,

        "total_benchmark_seconds":
            time.perf_counter() - start
    }

    report = {
        "schema_version": "1.0",

        "phase": "9.7.7.1",

        "configuration": {
            "importance_weights": WEIGHTS,

            "high_context_threshold":
                HIGH_CONTEXT_THRESHOLD,

            "low_retention_threshold":
                LOW_RETENTION_THRESHOLD
        },

        "summary": summary,

        "offline_tests": tests,

        "aspect_ratio_summaries":
            ratio_summaries,

        "planning_mode_summaries":
            mode_summaries,

        "context_results": results,

        "limitations": [
            "Context candidates are retained "
            "non-selected persistent tracks.",

            "Context importance uses heuristic weights.",

            "Spatial proximity does not prove "
            "semantic relevance.",

            "Missing observations are not scored.",

            "Bounding-box retention does not measure "
            "pixel-level visibility.",

            "Untracked objects and general background "
            "semantics are not evaluated.",

            "Split-screen retention uses union "
            "of source crop intersections.",

            "No camera trajectories are modified.",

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
    print("CONTEXT PRESERVATION SUMMARY")
    print("=" * 65)

    print(json.dumps(summary, indent=4))

    print("\nASPECT RATIO COMPARISON")

    print(
        json.dumps(
            ratio_summaries,
            indent=4
        )
    )

    print(f"\nReport saved: {REPORT_PATH}")

    if not passed:
        raise SystemExit(1)

    return report


if __name__ == "__main__":

    main()