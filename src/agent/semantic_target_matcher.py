
import math

from copy import deepcopy

from .context_builder import ContextBuilder
from .dynamic_schema import get_eligible_object_ids
from .intent_schema import validate_intent

DEFAULT_THRESHOLDS = {
    "min_similarity": 0.20,
    "min_margin": 0.03,
    "min_observations": 2
}

class SemanticTargetMatcher:

    def __init__(
        self,
        context_builder=None,
        thresholds=None
    ):

        self.context_builder = (
            context_builder
            if context_builder is not None
            else ContextBuilder()
        )

        self.thresholds = self.validate_thresholds(
            DEFAULT_THRESHOLDS
            if thresholds is None
            else thresholds
        )

    # ==========================================
    # 1. VALIDATE THRESHOLDS
    # ==========================================

    @staticmethod
    def validate_thresholds(thresholds):

        if set(thresholds) != set(DEFAULT_THRESHOLDS):
            raise ValueError(
                "Invalid semantic threshold names."
            )

        similarity = thresholds["min_similarity"]
        margin = thresholds["min_margin"]
        observations = thresholds["min_observations"]

        if (
            type(similarity) not in (int, float)
            or not math.isfinite(similarity)
            or not -1 <= similarity <= 1
        ):
            raise ValueError(
                "Invalid minimum similarity."
            )

        if (
            type(margin) not in (int, float)
            or not math.isfinite(margin)
            or not 0 <= margin <= 2
        ):
            raise ValueError(
                "Invalid similarity margin."
            )

        if (
            type(observations) is not int
            or observations < 1
        ):
            raise ValueError(
                "Invalid minimum observation count."
            )

        return deepcopy(thresholds)

    # ==========================================
    # 2. EVALUATE CANDIDATE EVIDENCE
    # ==========================================

    def evaluate_candidate(self, candidate):

        similarity = candidate.get(
            "semantic_similarity"
        )

        observations = candidate.get(
            "semantic_observation_count",
            0
        )

        if similarity is not None:

            if (
                type(similarity) not in (int, float)
                or not math.isfinite(similarity)
                or not -1 <= similarity <= 1
            ):
                raise ValueError(
                    "Invalid semantic similarity."
                )

        if (
            type(observations) is not int
            or observations < 0
        ):
            raise ValueError(
                "Invalid semantic observation count."
            )

        violations = []

        if similarity is None:

            violations.append(
                "missing_semantic_similarity"
            )

        if observations < self.thresholds[
            "min_observations"
        ]:

            violations.append(
                "insufficient_semantic_observations"
            )

        if (
            similarity is not None
            and similarity < self.thresholds[
                "min_similarity"
            ]
        ):

            violations.append(
                "below_similarity_threshold"
            )

        evidence_available = (
            similarity is not None
            and observations > 0
        )

        sufficient_observations = (
            evidence_available
            and observations >= self.thresholds[
                "min_observations"
            ]
        )

        return {
            "object_id": candidate["object_id"],

            "label": candidate.get("label"),

            "semantic_similarity": similarity,

            "semantic_observation_count":
                observations,

            "visual_importance": candidate.get(
                "visual_importance"
            ),

            "evidence_available":
                evidence_available,

            "sufficient_observations":
                sufficient_observations,

            "passes_semantic_threshold":
                not violations,

            "violations": violations
        }

    # ==========================================
    # 3. SEMANTIC RANKING
    # ==========================================

    @staticmethod
    def ranking_key(candidate):

        similarity = candidate[
            "semantic_similarity"
        ]

        return (
            similarity is None,

            -similarity
            if similarity is not None
            else 0,

            -candidate[
                "semantic_observation_count"
            ],

            candidate["object_id"]
        )

    # ==========================================
    # 4. FINALIZE RESULT
    # ==========================================

    @staticmethod
    def finalize(
        result,
        status,
        reason,
        recommended_id=None
    ):

        result["matching_status"] = status

        result["matching_reason"] = reason

        result["recommended_object_id"] = (
            recommended_id
        )

        result["semantic_match_supported"] = (
            status == "supported_match"
        )

        # CLIP similarity is not independent
        # verification of an object attribute.

        result["attribute_verified"] = False

        result["physical_identity_verified"] = False

        result["final_subject_selection_status"] = (
            "pending"
        )

        result["execution_feasibility"] = "pending"

        return result

    # ==========================================
    # 5. MATCH FROM EXISTING SCENE CONTEXT
    # ==========================================

    def match_from_context(self, context):

        intent = context["intent"]

        query = context.get("semantic_query")

        query_status = context.get(
            "semantic_query_status"
        )

        eligible_ids = set(
            get_eligible_object_ids(context)
        )

        candidates = [
            candidate
            for candidate in context["objects"]
            if candidate["object_id"] in eligible_ids
        ]

        candidate_ids = [
            candidate["object_id"]
            for candidate in candidates
        ]

        if len(candidate_ids) != len(
            set(candidate_ids)
        ):

            raise ValueError(
                "Duplicate semantic candidate IDs."
            )

        result = {
            "scene_id": context["scene_id"],

            "instruction": intent[
                "original_instruction"
            ],

            "target_category": intent[
                "target_category"
            ],

            "subject_mode": intent[
                "subject_mode"
            ],

            "requested_subject_count": intent.get(
                "subject_count"
            ),

            "semantic_query": query,

            "semantic_query_status": query_status,

            "target_evidence_status": context.get(
                "target_evidence_status"
            ),

            "thresholds": deepcopy(
                self.thresholds
            ),

            "eligible_candidate_count":
                len(candidates),

            "evaluated_candidate_count": 0,

            "observed_candidate_count": 0,

            "sufficiently_observed_count": 0,

            "qualified_candidate_count": 0,

            "missing_evidence_count": 0,

            "ranked_candidates": [],

            "qualified_object_ids": [],

            "best_observed_candidate_id": None,

            "best_similarity": None,

            "second_best_similarity": None,

            "similarity_margin": None,

            "omitted_object_count": context.get(
                "omitted_object_count",
                0
            ),

            "new_model_inference_calls": 0,

            "llm_calls": 0
        }

        # --------------------------------------
        # Handle missing or uncached queries
        # --------------------------------------

        if query is None or query_status == "not_requested":

            return self.finalize(
                result,
                "not_required",
                "No semantic query was requested."
            )

        if query_status == "uncached":

            return self.finalize(
                result,
                "uncached_query",
                "Requested query has no cached evidence."
            )

        if query_status != "cached":

            raise ValueError(
                "Unknown semantic query status."
            )

        if not candidates:

            return self.finalize(
                result,
                "no_eligible_candidate",
                "No eligible persistent track matches "
                "the requested category."
            )

        # --------------------------------------
        # Evaluate and rank semantic evidence
        # --------------------------------------

        evaluated = [
            self.evaluate_candidate(candidate)
            for candidate in candidates
        ]

        evaluated.sort(
            key=self.ranking_key
        )

        observed = [
            candidate
            for candidate in evaluated
            if candidate["evidence_available"]
        ]

        sufficiently_observed = [
            candidate
            for candidate in observed
            if candidate["sufficient_observations"]
        ]

        qualified = [
            candidate
            for candidate in evaluated
            if candidate["passes_semantic_threshold"]
        ]

        result.update({
            "evaluated_candidate_count":
                len(evaluated),

            "observed_candidate_count":
                len(observed),

            "sufficiently_observed_count":
                len(sufficiently_observed),

            "qualified_candidate_count":
                len(qualified),

            "missing_evidence_count": (
                len(evaluated) - len(observed)
            ),

            "ranked_candidates": evaluated,

            "qualified_object_ids": [
                candidate["object_id"]
                for candidate in qualified
            ]
        })

        if not observed:

            return self.finalize(
                result,
                "missing_evidence",
                "No candidate has usable semantic evidence."
            )

        best = observed[0]

        result["best_observed_candidate_id"] = (
            best["object_id"]
        )

        result["best_similarity"] = best[
            "semantic_similarity"
        ]

        if len(observed) >= 2:

            second = observed[1]

            result["second_best_similarity"] = (
                second["semantic_similarity"]
            )

            result["similarity_margin"] = (
                best["semantic_similarity"]
                - second["semantic_similarity"]
            )

        # --------------------------------------
        # Check absolute evidence strength
        # --------------------------------------

        if not sufficiently_observed:

            return self.finalize(
                result,
                "insufficient_observations",
                "Candidates have too few semantic "
                "observations."
            )

        if not best["sufficient_observations"]:

            return self.finalize(
                result,
                "insufficient_observations",
                "The strongest observed candidate "
                "has insufficient observations."
            )

        if best["semantic_similarity"] < (
            self.thresholds["min_similarity"]
        ):

            return self.finalize(
                result,
                "weak_match",
                "Best similarity is below the "
                "absolute threshold."
            )

        # --------------------------------------
        # Avoid claiming uniqueness when some
        # competing candidates lack evidence
        # --------------------------------------

        if (
            len(sufficiently_observed) != len(evaluated)
            or result["omitted_object_count"] > 0
        ):

            return self.finalize(
                result,
                "incomplete_evidence",
                "Some competing candidates may lack "
                "sufficient semantic evidence."
            )

        # --------------------------------------
        # Check similarity margin
        # --------------------------------------

        margin = result["similarity_margin"]

        if margin is not None:

            if (
                margin <= 1e-12
                or margin + 1e-12
                < self.thresholds["min_margin"]
            ):

                return self.finalize(
                    result,
                    "ambiguous_match",
                    "Leading candidates have similar "
                    "semantic scores."
                )

        # --------------------------------------
        # Multiple-subject requests require
        # group-level semantic reasoning
        # --------------------------------------

        count = intent.get("subject_count")

        if (
            intent["subject_mode"] in ("multiple", "all")
            or (count is not None and count > 1)
        ):

            return self.finalize(
                result,
                "group_reasoning_required",
                "Semantic candidates are available, "
                "but group selection is required."
            )

        # --------------------------------------
        # Recommend a supported target
        # --------------------------------------

        return self.finalize(
            result,
            "supported_match",
            "Candidate satisfies configured semantic "
            "evidence requirements.",
            best["object_id"]
        )

    # ==========================================
    # 6. PUBLIC MATCHING INTERFACE
    # ==========================================

    def match(self, scene_id, intent):

        validate_intent(intent)

        context = (
            self.context_builder.build_scene_context(
                scene_id,
                intent
            )
        )

        return self.match_from_context(context)