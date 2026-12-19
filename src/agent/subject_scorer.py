
import math

from copy import deepcopy

DEFAULT_WEIGHTS = {
    "visual_importance": 0.45,
    "tracking_coverage": 0.35,
    "semantic_similarity": 0.20
}

class SubjectScorer:

    def __init__(self, weights=None):

        self.weights = self.validate_weights(
            DEFAULT_WEIGHTS if weights is None else weights
        )

    # ==============================================
    # 1. WEIGHT VALIDATION
    # ==============================================

    @staticmethod
    def validate_weights(weights):

        if set(weights) != set(DEFAULT_WEIGHTS):

            raise ValueError(
                "Invalid scoring feature names."
            )

        for name, value in weights.items():

            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value < 0
            ):

                raise ValueError(
                    f"Invalid weight: {name}"
                )

        total = sum(weights.values())

        if not math.isfinite(total) or total <= 0:

            raise ValueError(
                "Total weight must be positive and finite."
            )

        # Normalize weights so their sum becomes 1
        return {
            name: value / total
            for name, value in weights.items()
        }

    # ==============================================
    # 2. FEATURE VALIDATION
    # ==============================================

    @staticmethod
    def validate_feature(value, minimum, maximum, name):

        if value is None:

            return None

        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or not minimum <= value <= maximum
        ):

            raise ValueError(
                f"Invalid feature value: {name} = {value}"
            )

        return float(value)

    # ==============================================
    # 3. FEATURE NORMALIZATION
    # ==============================================

    def normalize_features(self, candidate):

        visual = self.validate_feature(
            candidate.get("visual_importance"),
            0,
            1,
            "visual_importance"
        )

        coverage = self.validate_feature(
            candidate.get("tracking_coverage_percent"),
            0,
            100,
            "tracking_coverage_percent"
        )

        semantic = self.validate_feature(
            candidate.get("semantic_similarity"),
            -1,
            1,
            "semantic_similarity"
        )

        return {

            "visual_importance":
                visual,

            "tracking_coverage":
                coverage / 100
                if coverage is not None
                else None,

            "semantic_similarity":
                (semantic + 1) / 2
                if semantic is not None
                else None
        }

    # ==============================================
    # 4. WEIGHTED SUBJECT SCORING
    # ==============================================

    def score_candidate(
        self,
        candidate,
        semantic_requested=True
    ):

        features = self.normalize_features(candidate)

        # Semantic evidence is not required when
        # the user has not requested a semantic query.

        applicable_weights = {

            name: weight

            for name, weight in self.weights.items()

            if weight > 0
            and (
                name != "semantic_similarity"
                or semantic_requested
            )
        }

        available_weights = {

            name: weight

            for name, weight in applicable_weights.items()

            if features[name] is not None
        }

        applicable_total = sum(
            applicable_weights.values()
        )

        available_total = sum(
            available_weights.values()
        )

        missing_features = [

            name

            for name in applicable_weights

            if features[name] is None
        ]

        result = deepcopy(candidate)

        result["normalized_features"] = features

        result["missing_scoring_features"] = (
            missing_features
        )

        result["evidence_completeness_percent"] = round(
            available_total / applicable_total * 100,
            4
        ) if applicable_total > 0 else None

        # No usable weighted evidence
        if available_total <= 0:

            result.update({

                "effective_weights": {},

                "feature_contributions": {},

                "subject_score": None,

                "scoring_status": "unscorable"
            })

            return result

        # Redistribute weights over available features
        effective_weights = {

            name: weight / available_total

            for name, weight in available_weights.items()
        }

        contributions = {

            name: features[name] * weight

            for name, weight in effective_weights.items()
        }

        score = sum(contributions.values())

        result.update({

            "effective_weights":
                effective_weights,

            "feature_contributions":
                contributions,

            "subject_score":
                score,

            "scoring_status": (
                "partial_evidence"
                if missing_features
                else "complete_evidence"
            )
        })

        return result

    # ==============================================
    # 5. DETERMINISTIC SORTING
    # ==============================================

    @staticmethod
    def ranking_key(candidate):

        score = candidate["subject_score"]

        completeness = candidate[
            "evidence_completeness_percent"
        ]

        return (

            score is None,

            -score if score is not None else 0,

            -completeness
            if completeness is not None else 0,

            candidate["object_id"]
        )

    # ==============================================
    # 6. RANK ALL ELIGIBLE CANDIDATES
    # ==============================================

    def rank_candidates(self, extraction_result):

        candidates = extraction_result["candidates"]

        semantic_requested = (
            extraction_result["semantic_query_status"]
            != "not_requested"
        )

        seen_ids = set()

        scored_candidates = []

        for candidate in candidates:

            object_id = candidate["object_id"]

            if object_id in seen_ids:

                raise ValueError(
                    f"Duplicate candidate: {object_id}"
                )

            seen_ids.add(object_id)

            scored = self.score_candidate(
                candidate,
                semantic_requested
            )

            scored_candidates.append(scored)

        # Sort by score, evidence completeness and ID
        scored_candidates.sort(
            key=self.ranking_key
        )

        rank = 0

        for candidate in scored_candidates:

            if candidate["subject_score"] is None:

                candidate["rank"] = None

            else:

                rank += 1

                candidate["rank"] = rank

        scorable_candidates = [

            candidate

            for candidate in scored_candidates

            if candidate["subject_score"] is not None
        ]

        top_candidate = (
            scorable_candidates[0]
            if scorable_candidates
            else None
        )

        score_margin = None

        if len(scorable_candidates) >= 2:

            score_margin = (
                scorable_candidates[0]["subject_score"]
                - scorable_candidates[1]["subject_score"]
            )

        result = deepcopy(extraction_result)

        result.update({

            "scoring_weights":
                deepcopy(self.weights),

            "semantic_scoring_requested":
                semantic_requested,

            "scorable_candidate_count":
                len(scorable_candidates),

            "unscorable_candidate_count":
                len(candidates) - len(scorable_candidates),

            "ranked_candidates":
                scored_candidates,

            "top_ranked_candidate_id": (
                top_candidate["object_id"]
                if top_candidate
                else None
            ),

            "top_candidate_score": (
                top_candidate["subject_score"]
                if top_candidate
                else None
            ),

            "top_two_score_margin":
                score_margin,

            "subject_scoring_status":
                "completed",

            "final_subject_selection_status":
                "pending",

            "temporal_feasibility":
                "pending",

            "execution_feasibility":
                "pending"
        })

        return result