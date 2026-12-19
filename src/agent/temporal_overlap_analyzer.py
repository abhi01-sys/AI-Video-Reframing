
import json
import math

from pathlib import Path
from copy import deepcopy
from itertools import combinations
from collections import Counter

DEFAULT_THRESHOLDS = {
    "min_shared_frames": 3,
    "min_scene_coverage_percent": 20.0,
    "min_continuous_seconds": 0.10
}

class TemporalOverlapAnalyzer:

    def __init__(
        self,
        metadata_path=(
            "output/semantic_metadata/"
            "unified_scene_metadata.json"
        ),
        thresholds=None
    ):
        self.metadata_path = Path(metadata_path)

        with self.metadata_path.open(
            "r", encoding="utf-8-sig"
        ) as file:
            self.metadata = json.load(file)

        self.fps = float(
            self.metadata["video_info"]["fps"]
        )

        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Invalid video FPS.")

        self.thresholds = self.validate_thresholds(
            DEFAULT_THRESHOLDS
            if thresholds is None
            else thresholds
        )

        self.scenes = {
            scene["scene_id"]: scene
            for scene in self.metadata["scenes"]
        }

        self.trajectory_cache = {}

    # ==============================================
    # 1. VALIDATE THRESHOLDS
    # ==============================================

    @staticmethod
    def validate_thresholds(thresholds):

        if set(thresholds) != set(DEFAULT_THRESHOLDS):
            raise ValueError("Invalid threshold names.")

        result = dict(thresholds)

        for name, value in result.items():

            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    f"Invalid threshold: {name}"
                )

        if (
            type(result["min_shared_frames"]) is not int
            or result["min_shared_frames"] < 1
        ):
            raise ValueError(
                "Minimum shared frames must be a positive integer."
            )

        if result["min_scene_coverage_percent"] > 100:
            raise ValueError(
                "Scene coverage threshold cannot exceed 100."
            )

        return result

    # ==============================================
    # 2. RETRIEVE SCENE
    # ==============================================

    def get_scene(self, scene_id):

        if scene_id not in self.scenes:
            raise ValueError(
                f"Unknown scene: {scene_id}"
            )

        return self.scenes[scene_id]

    # ==============================================
    # 3. EXTRACT ACTUAL TRACKED FRAME IDS
    # ==============================================

    def get_track_frames(self, scene_id, object_id):

        cache_key = (scene_id, object_id)

        if cache_key in self.trajectory_cache:
            return self.trajectory_cache[cache_key]

        scene = self.get_scene(scene_id)

        start_frame = scene["start_frame"]
        end_frame = scene["end_frame"]

        obj = next(
            (
                item
                for item in scene["persistent_objects"]
                if item["object_id"] == object_id
            ),
            None
        )

        if obj is None:
            result = {
                "frames": frozenset(),
                "status": "object_not_found",
                "duplicate_frame_count": 0,
                "invalid_frame_count": 0
            }

            self.trajectory_cache[cache_key] = result

            return result

        trajectory = obj.get("trajectory")

        if not isinstance(trajectory, list):
            raise ValueError(
                f"Unexpected trajectory format for {object_id}. "
                "Expected a list of frame records."
            )

        frames = set()

        duplicates = 0
        invalid = 0

        for position in trajectory:

            if not isinstance(position, dict):
                invalid += 1
                continue

            frame_id = position.get("frame_id")

            if (
                type(frame_id) is not int
                or not start_frame <= frame_id < end_frame
            ):
                invalid += 1
                continue

            if frame_id in frames:
                duplicates += 1

            frames.add(frame_id)

        expected_count = obj.get("tracked_frames")

        if invalid > 0:
            status = "invalid_trajectory_records"

        elif not frames:
            status = "empty_trajectory"

        elif expected_count != len(frames):
            status = "frame_count_mismatch"

        else:
            status = "available"

        result = {
            "frames": frozenset(frames),
            "status": status,
            "duplicate_frame_count": duplicates,
            "invalid_frame_count": invalid,
            "expected_tracked_frames": expected_count
        }

        self.trajectory_cache[cache_key] = result

        return result

    # ==============================================
    # 4. CONSECUTIVE FRAME RUNS
    # ==============================================

    @staticmethod
    def get_continuous_runs(frames):

        ordered = sorted(set(frames))

        if not ordered:
            return []

        runs = []

        start = ordered[0]
        previous = ordered[0]

        for frame_id in ordered[1:]:

            if frame_id != previous + 1:

                runs.append({
                    "start_frame": start,
                    "end_frame_exclusive": previous + 1,
                    "frame_count": previous - start + 1
                })

                start = frame_id

            previous = frame_id

        runs.append({
            "start_frame": start,
            "end_frame_exclusive": previous + 1,
            "frame_count": previous - start + 1
        })

        return runs

    # ==============================================
    # 5. CALCULATE TEMPORAL METRICS
    # ==============================================

    @staticmethod
    def calculate_overlap(
        frames_a,
        frames_b,
        total_scene_frames,
        fps
    ):

        if total_scene_frames <= 0 or fps <= 0:
            raise ValueError(
                "Scene length and FPS must be positive."
            )

        frames_a = set(frames_a)
        frames_b = set(frames_b)

        intersection = frames_a & frames_b
        union = frames_a | frames_b

        shared_count = len(intersection)

        shorter_count = min(
            len(frames_a),
            len(frames_b)
        )

        runs = TemporalOverlapAnalyzer.get_continuous_runs(
            intersection
        )

        longest_run = max(
            (run["frame_count"] for run in runs),
            default=0
        )

        return {
            "subject_a_frames": len(frames_a),
            "subject_b_frames": len(frames_b),
            "shared_frame_count": shared_count,
            "union_frame_count": len(union),

            "temporal_iou": (
                shared_count / len(union)
                if union else None
            ),

            "overlap_coefficient": (
                shared_count / shorter_count
                if shorter_count else None
            ),

            "simultaneous_scene_coverage_percent": (
                shared_count / total_scene_frames * 100
            ),

            "subject_a_overlap_percent": (
                shared_count / len(frames_a) * 100
                if frames_a else None
            ),

            "subject_b_overlap_percent": (
                shared_count / len(frames_b) * 100
                if frames_b else None
            ),

            "total_overlap_seconds": (
                shared_count / fps
            ),

            "continuous_overlap_runs": runs,

            "longest_continuous_overlap_frames": (
                longest_run
            ),

            "longest_continuous_overlap_seconds": (
                longest_run / fps
            ),

            "shared_frames": sorted(intersection)
        }

    # ==============================================
    # 6. TEMPORAL COMPATIBILITY
    # ==============================================

    def classify_pair(self, metrics):

        if metrics["shared_frame_count"] == 0:
            return "no_overlap"

        conditions = [

            metrics["shared_frame_count"]
            >= self.thresholds["min_shared_frames"],

            metrics["simultaneous_scene_coverage_percent"]
            >= self.thresholds[
                "min_scene_coverage_percent"
            ],

            metrics["longest_continuous_overlap_seconds"]
            >= self.thresholds[
                "min_continuous_seconds"
            ]
        ]

        if all(conditions):
            return "compatible"

        return "weak_overlap"

    # ==============================================
    # 7. ANALYZE A SUBJECT PAIR
    # ==============================================

    def analyze_pair(
        self,
        scene_id,
        object_a,
        object_b
    ):

        if object_a == object_b:
            raise ValueError(
                "A subject cannot be paired with itself."
            )

        scene = self.get_scene(scene_id)

        total_frames = (
            scene["end_frame"]
            - scene["start_frame"]
        )

        track_a = self.get_track_frames(
            scene_id, object_a
        )

        track_b = self.get_track_frames(
            scene_id, object_b
        )

        result = {
            "object_a": object_a,
            "object_b": object_b,
            "trajectory_status_a": track_a["status"],
            "trajectory_status_b": track_b["status"]
        }

        if (
            track_a["status"] != "available"
            or track_b["status"] != "available"
        ):
            result.update({
                "metrics": None,
                "compatibility_status":
                    "insufficient_trajectory_evidence"
            })

            return result

        metrics = self.calculate_overlap(
            track_a["frames"],
            track_b["frames"],
            total_frames,
            self.fps
        )

        result.update({
            "metrics": metrics,
            "compatibility_status":
                self.classify_pair(metrics)
        })

        return result

    # ==============================================
    # 8. SCENE-LEVEL CO-OCCURRENCE
    # ==============================================

    def analyze_cooccurrence(
        self,
        scene_id,
        object_ids,
        requested_count=None
    ):

        scene = self.get_scene(scene_id)

        start = scene["start_frame"]
        end = scene["end_frame"]

        frame_counts = Counter()

        unavailable_ids = []

        for object_id in object_ids:

            track = self.get_track_frames(
                scene_id, object_id
            )

            if track["status"] != "available":

                unavailable_ids.append(object_id)

                continue

            frame_counts.update(track["frames"])

        distribution = Counter(
            frame_counts.get(frame_id, 0)
            for frame_id in range(start, end)
        )

        maximum = max(
            distribution.keys(),
            default=0
        )

        requested_frames = None

        requested_coverage = None

        requested_runs = None

        if requested_count is not None:

            requested_frames = [
                frame_id
                for frame_id in range(start, end)
                if frame_counts.get(frame_id, 0)
                >= requested_count
            ]

            requested_coverage = (
                len(requested_frames)
                / (end - start) * 100
            )

            requested_runs = self.get_continuous_runs(
                requested_frames
            )

        return {
            "maximum_simultaneous_tracks": maximum,

            "cooccurrence_distribution": {
                str(count): frames
                for count, frames
                in sorted(distribution.items())
            },

            "requested_track_count": requested_count,

            "frames_meeting_requested_count": (
                len(requested_frames)
                if requested_frames is not None
                else None
            ),

            "requested_count_coverage_percent":
                requested_coverage,

            "requested_count_continuous_runs":
                requested_runs,

            "unavailable_trajectory_ids":
                unavailable_ids,

            "cooccurrence_evidence_complete":
                not unavailable_ids
        }

    # ==============================================
    # 9. ANALYZE RANKED CANDIDATES
    # ==============================================

    def analyze_candidates(self, ranking_result):

        scene_id = ranking_result["scene_id"]

        scene = self.get_scene(scene_id)

        total_frames = (
            scene["end_frame"]
            - scene["start_frame"]
        )

        if total_frames <= 0:
            raise ValueError("Invalid scene length.")

        if total_frames != ranking_result["total_scene_frames"]:
            raise ValueError(
                "Ranking and trajectory scene lengths differ."
            )

        candidates = ranking_result["ranked_candidates"]

        object_ids = [
            candidate["object_id"]
            for candidate in candidates
        ]

        if len(object_ids) != len(set(object_ids)):
            raise ValueError("Duplicate candidate IDs.")

        pairwise_results = []

        matrix = {
            object_id: {}
            for object_id in object_ids
        }

        trajectory_checks = []

        for candidate in candidates:

            object_id = candidate["object_id"]

            track = self.get_track_frames(
                scene_id, object_id
            )

            count_matches = (
                len(track["frames"])
                == candidate["tracked_frames"]
            )

            if (
                track["status"] == "available"
                and not count_matches
            ):
                raise ValueError(
                    f"Ranking frame count mismatch: {object_id}"
                )

            trajectory_checks.append({
                "object_id": object_id,
                "status": track["status"],
                "tracked_frames_from_metadata":
                    len(track["frames"]),
                "tracked_frames_from_ranking":
                    candidate["tracked_frames"],
                "frame_count_matches": count_matches,
                "duplicate_frame_count":
                    track["duplicate_frame_count"],
                "invalid_frame_count":
                    track["invalid_frame_count"]
            })

            matrix[object_id][object_id] = {
                "status": "self",
                "temporal_iou": (
                    1.0
                    if track["status"] == "available"
                    else None
                )
            }

        for object_a, object_b in combinations(
            object_ids, 2
        ):

            pair = self.analyze_pair(
                scene_id, object_a, object_b
            )

            pairwise_results.append(pair)

            entry = {
                "status": pair["compatibility_status"],
                "temporal_iou": (
                    pair["metrics"]["temporal_iou"]
                    if pair["metrics"] is not None
                    else None
                )
            }

            matrix[object_a][object_b] = dict(entry)
            matrix[object_b][object_a] = dict(entry)

        requested_count = ranking_result.get(
            "requested_subject_count"
        )

        if (
            requested_count is None
            and ranking_result["subject_mode"] == "multiple"
        ):
            requested_count = 2

        cooccurrence = self.analyze_cooccurrence(
            scene_id,
            object_ids,
            requested_count
        )

        compatible_pairs = [
            [pair["object_a"], pair["object_b"]]
            for pair in pairwise_results
            if pair["compatibility_status"] == "compatible"
        ]

        precondition = ranking_result["precondition"]

        if not precondition["proceed"]:

            temporal_status = "blocked_by_precondition"

        elif requested_count is None or requested_count < 2:

            temporal_status = "not_required"

        elif not cooccurrence[
            "cooccurrence_evidence_complete"
        ]:

            temporal_status = "insufficient_trajectory_evidence"

        elif (
            cooccurrence["maximum_simultaneous_tracks"]
            < requested_count
        ):

            temporal_status = "insufficient_simultaneous_tracks"

        elif requested_count == 2:

            temporal_status = (
                "compatible_pair_available"
                if compatible_pairs
                else "no_compatible_pair"
            )

        else:

            # A maximum count alone cannot establish
            # a stable group of three or more subjects.

            temporal_status = "group_analysis_required"

        result = deepcopy(ranking_result)

        result.update({
            "temporal_thresholds":
                deepcopy(self.thresholds),

            "trajectory_checks":
                trajectory_checks,

            "pairwise_overlap_results":
                pairwise_results,

            "temporal_compatibility_matrix":
                matrix,

            "compatible_pairs":
                compatible_pairs,

            "cooccurrence_analysis":
                cooccurrence,

            "temporal_analysis_status":
                "completed",

            "temporal_feasibility":
                temporal_status,

            "final_subject_selection_status":
                "pending",

            "execution_feasibility":
                "pending"
        })

        return result