
import math

from copy import deepcopy
from itertools import combinations

from .temporal_overlap_analyzer import (
    TemporalOverlapAnalyzer
)


DEFAULT_GROUP_WEIGHTS = {
    "mean_subject_score": 0.60,
    "joint_temporal_coverage": 0.30,
    "minimum_subject_score": 0.10
}


class MultiSubjectSelector:

    def __init__(
        self,
        temporal_analyzer=None,
        weights=None,
        max_combinations=10000
    ):

        self.analyzer = (
            temporal_analyzer
            if temporal_analyzer is not None
            else TemporalOverlapAnalyzer()
        )

        self.weights = self.validate_weights(
            DEFAULT_GROUP_WEIGHTS
            if weights is None
            else weights
        )

        if (
            type(max_combinations) is not int
            or max_combinations < 1
        ):
            raise ValueError(
                "max_combinations must be a positive integer."
            )

        self.max_combinations = max_combinations

    # ==============================================
    # 1. VALIDATE GROUP WEIGHTS
    # ==============================================

    @staticmethod
    def validate_weights(weights):

        if set(weights) != set(DEFAULT_GROUP_WEIGHTS):
            raise ValueError("Invalid group weight names.")

        for name, value in weights.items():

            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    f"Invalid group weight: {name}"
                )

        total = sum(weights.values())

        if not math.isfinite(total) or total <= 0:
            raise ValueError(
                "Total group weight must be positive."
            )

        return {
            name: value / total
            for name, value in weights.items()
        }

    # ==============================================
    # 2. RESOLVE REQUESTED SUBJECT COUNT
    # ==============================================

    @staticmethod
    def resolve_subject_count(analysis):

        mode = analysis["subject_mode"]

        count = analysis.get(
            "requested_subject_count"
        )

        if count is not None:

            if type(count) is not int or count < 1:
                raise ValueError(
                    "Invalid requested subject count."
                )

            if mode == "single" and count != 1:
                raise ValueError(
                    "Single mode requires one subject."
                )

            if mode == "multiple" and count < 2:
                raise ValueError(
                    "Multiple mode requires at least two subjects."
                )

            return count

        if mode == "single":
            return 1

        if mode == "multiple":
            return 2

        # Auto, all and unspecified specific requests
        # require additional reasoning.
        return None

    # ==============================================
    # 3. CALCULATE JOINT TEMPORAL INTERSECTION
    # ==============================================

    @staticmethod
    def calculate_group_overlap(
        frame_sets,
        total_scene_frames,
        fps
    ):

        if (
            type(total_scene_frames) is not int
            or total_scene_frames <= 0
            or not math.isfinite(fps)
            or fps <= 0
        ):
            raise ValueError(
                "Invalid scene length or FPS."
            )

        sets = [
            set(frames)
            for frames in frame_sets
        ]

        if not sets:
            raise ValueError(
                "At least one frame set is required."
            )

        joint_frames = set.intersection(*sets)

        union_frames = set.union(*sets)

        if len(union_frames) > total_scene_frames:
            raise ValueError(
                "Frame count exceeds scene length."
            )

        runs = (
            TemporalOverlapAnalyzer
            .get_continuous_runs(joint_frames)
        )

        longest_run = max(
            (
                run["frame_count"]
                for run in runs
            ),
            default=0
        )

        shortest_track = min(
            len(frames)
            for frames in sets
        )

        shared_count = len(joint_frames)

        return {
            "group_size": len(sets),

            "shared_frame_count": shared_count,

            "union_frame_count": len(union_frames),

            "group_temporal_iou": (
                shared_count / len(union_frames)
                if union_frames
                else None
            ),

            "group_overlap_coefficient": (
                shared_count / shortest_track
                if shortest_track
                else None
            ),

            "joint_scene_coverage_percent": (
                shared_count
                / total_scene_frames * 100
            ),

            "total_overlap_seconds": (
                shared_count / fps
            ),

            "longest_continuous_overlap_frames":
                longest_run,

            "longest_continuous_overlap_seconds": (
                longest_run / fps
            ),

            "continuous_overlap_runs": runs,

            "shared_frames": sorted(joint_frames)
        }

    # ==============================================
    # 4. VALIDATE GROUP TEMPORAL CONSTRAINTS
    # ==============================================

    def validate_group_overlap(self, metrics):

        thresholds = self.analyzer.thresholds

        violations = []

        if metrics["shared_frame_count"] == 0:
            violations.append("no_joint_overlap")

        if (
            metrics["shared_frame_count"]
            < thresholds["min_shared_frames"]
        ):
            violations.append(
                "insufficient_shared_frames"
            )

        if (
            metrics["joint_scene_coverage_percent"]
            < thresholds[
                "min_scene_coverage_percent"
            ]
        ):
            violations.append(
                "insufficient_scene_coverage"
            )

        if (
            metrics[
                "longest_continuous_overlap_seconds"
            ]
            < thresholds["min_continuous_seconds"]
        ):
            violations.append(
                "insufficient_continuous_overlap"
            )

        return {
            "valid": not violations,
            "violations": violations
        }

    # ==============================================
    # 5. CALCULATE GROUP SCORE
    # ==============================================

    def calculate_group_score(
        self,
        subject_scores,
        joint_coverage_percent
    ):

        if not subject_scores:
            raise ValueError(
                "Subject scores cannot be empty."
            )

        for score in subject_scores:

            if (
                type(score) not in (int, float)
                or not math.isfinite(score)
                or not -1e-9 <= score <= 1 + 1e-9
            ):
                raise ValueError(
                    "Invalid subject score."
                )

        if (
            not math.isfinite(joint_coverage_percent)
            or not 0 <= joint_coverage_percent <= 100
        ):
            raise ValueError(
                "Invalid joint temporal coverage."
            )

        # Handle tiny floating-point boundary errors.
        scores = [
            min(1.0, max(0.0, score))
            for score in subject_scores
        ]

        features = {
            "mean_subject_score": (
                sum(scores) / len(scores)
            ),

            "joint_temporal_coverage": (
                joint_coverage_percent / 100
            ),

            "minimum_subject_score": min(scores)
        }

        contributions = {
            name: value * self.weights[name]
            for name, value in features.items()
        }

        return {
            "group_score": sum(
                contributions.values()
            ),

            "group_features": features,

            "group_score_contributions":
                contributions
        }

    # ==============================================
    # 6. EVALUATE A SUBJECT COMBINATION
    # ==============================================

    def evaluate_group(
        self,
        scene_id,
        candidates
    ):

        object_ids = sorted(
            candidate["object_id"]
            for candidate in candidates
        )

        if len(object_ids) != len(set(object_ids)):
            raise ValueError(
                "Duplicate objects in subject group."
            )

        result = {
            "object_ids": object_ids,
            "group_size": len(object_ids),
            "valid": False,
            "group_score": None,
            "temporal_metrics": None,
            "violations": []
        }

        if not candidates:
            result["violations"].append(
                "empty_group"
            )

            return result

        scores = [
            candidate["subject_score"]
            for candidate in candidates
        ]

        if any(score is None for score in scores):
            result["violations"].append(
                "unscorable_subject"
            )

            return result

        frame_sets = []

        for object_id in object_ids:

            track = self.analyzer.get_track_frames(
                scene_id,
                object_id
            )

            if track["status"] != "available":

                result["violations"].append(
                    f"unavailable_trajectory:{object_id}"
                )

            else:

                frame_sets.append(
                    track["frames"]
                )

        if result["violations"]:
            return result

        scene = self.analyzer.get_scene(scene_id)

        total_frames = (
            scene["end_frame"]
            - scene["start_frame"]
        )

        metrics = self.calculate_group_overlap(
            frame_sets,
            total_frames,
            self.analyzer.fps
        )

        result["temporal_metrics"] = metrics

        validation = self.validate_group_overlap(
            metrics
        )

        result["violations"] = (
            validation["violations"]
        )

        if not validation["valid"]:
            return result

        scoring = self.calculate_group_score(
            scores,
            metrics[
                "joint_scene_coverage_percent"
            ]
        )

        result.update(scoring)

        completeness_values = [
            candidate[
                "evidence_completeness_percent"
            ]
            for candidate in candidates
        ]

        result["minimum_evidence_completeness"] = (
            min(completeness_values)
            if all(
                value is not None
                for value in completeness_values
            )
            else None
        )

        result["valid"] = True

        return result

    # ==============================================
    # 7. DETERMINISTIC GROUP RANKING
    # ==============================================

    @staticmethod
    def group_ranking_key(group):

        completeness = group[
            "minimum_evidence_completeness"
        ]

        return (
            -group["group_score"],

            -group["temporal_metrics"][
                "joint_scene_coverage_percent"
            ],

            -completeness
            if completeness is not None
            else 0,

            tuple(group["object_ids"])
        )

    # ==============================================
    # 8. FINALIZE SELECTION RESULT
    # ==============================================

    @staticmethod
    def finalize(
        result,
        status,
        reason,
        selected_ids=None
    ):

        selected_ids = (
            []
            if selected_ids is None
            else list(selected_ids)
        )

        selected_set = set(selected_ids)

        result["selection_status"] = status

        result["selection_reason"] = reason

        result["selected_objects"] = selected_ids

        result["selected_subject_count"] = len(
            selected_ids
        )

        result[
            "final_subject_selection_status"
        ] = status

        result["execution_feasibility"] = "pending"

        result["physical_identity_verified"] = False

        for candidate in result["ranked_candidates"]:

            candidate["selection_status"] = (
                "selected"
                if candidate["object_id"] in selected_set
                else "not_selected"
            )

        return result

    # ==============================================
    # 9. MAIN SUBJECT SELECTION PIPELINE
    # ==============================================

    def select_subjects(self, analysis):

        result = deepcopy(analysis)

        result.update({
            "group_scoring_weights":
                deepcopy(self.weights),

            "required_subject_count": None,

            "possible_combination_count": 0,

            "evaluated_combination_count": 0,

            "valid_combination_count": 0,

            "rejected_combination_count": 0,

            "evaluated_groups": [],

            "ranked_valid_groups": [],

            "best_group": None,

            "group_score_margin": None,

            "selection_search_complete": False
        })

        # Respect existing deterministic preconditions.
        if not analysis["precondition"]["proceed"]:

            return self.finalize(
                result,
                "blocked_by_precondition",
                analysis["precondition"].get(
                    "reason",
                    "Planning precondition failed."
                )
            )

        if analysis["temporal_thresholds"] != (
            self.analyzer.thresholds
        ):
            raise ValueError(
                "Temporal threshold configurations differ."
            )

        if (
            analysis["subject_mode"] == "specific"
            and not analysis.get(
                "attribute_verified",
                False
            )
        ):
            return self.finalize(
                result,
                "insufficient_evidence",
                "Requested subject attribute is unverified."
            )

        count = self.resolve_subject_count(
            analysis
        )

        result["required_subject_count"] = count

        if count is None:

            return self.finalize(
                result,
                "deferred",
                "Subject count requires later reasoning "
                "or full-scene layout planning."
            )

        candidates = analysis["ranked_candidates"]

        object_ids = [
            candidate["object_id"]
            for candidate in candidates
        ]

        if len(object_ids) != len(set(object_ids)):
            raise ValueError(
                "Duplicate candidate IDs."
            )

        scorable = [
            candidate
            for candidate in candidates
            if candidate["subject_score"] is not None
        ]

        if len(scorable) < count:

            return self.finalize(
                result,
                "insufficient_evidence",
                "Insufficient scorable candidates."
            )

        # Single-subject selection reuses the
        # existing deterministic subject ranking.
        if count == 1:

            candidate = scorable[0]

            track = self.analyzer.get_track_frames(
                analysis["scene_id"],
                candidate["object_id"]
            )

            if track["status"] != "available":

                return self.finalize(
                    result,
                    "insufficient_evidence",
                    "Top candidate trajectory is unavailable."
                )

            result["selection_search_complete"] = True

            return self.finalize(
                result,
                "selected",
                "Highest-ranked eligible subject.",
                [candidate["object_id"]]
            )

        # Multi-subject selection requires joint
        # trajectory evidence for the entire group.
        possible_count = math.comb(
            len(scorable),
            count
        )

        result[
            "possible_combination_count"
        ] = possible_count

        # Prevent combinatorial explosion.
        if possible_count > self.max_combinations:

            return self.finalize(
                result,
                "search_limit_exceeded",
                "Combination count exceeds the "
                "configured exhaustive search limit."
            )

        evaluated_groups = []

        for group in combinations(
            scorable,
            count
        ):

            evaluated = self.evaluate_group(
                analysis["scene_id"],
                group
            )

            evaluated_groups.append(evaluated)

        valid_groups = [
            group
            for group in evaluated_groups
            if group["valid"]
        ]

        valid_groups.sort(
            key=self.group_ranking_key
        )

        result.update({
            "evaluated_groups":
                evaluated_groups,

            "evaluated_combination_count":
                len(evaluated_groups),

            "valid_combination_count":
                len(valid_groups),

            "rejected_combination_count": (
                len(evaluated_groups)
                - len(valid_groups)
            ),

            "ranked_valid_groups":
                valid_groups,

            "selection_search_complete":
                True
        })

        if not valid_groups:

            return self.finalize(
                result,
                "insufficient_evidence",
                "No group satisfies joint "
                "temporal constraints."
            )

        best_group = valid_groups[0]

        result["best_group"] = best_group

        if len(valid_groups) >= 2:

            result["group_score_margin"] = (
                valid_groups[0]["group_score"]
                - valid_groups[1]["group_score"]
            )

        return self.finalize(
            result,
            "selected",
            "Highest-scoring temporally compatible group.",
            best_group["object_ids"]
        )
