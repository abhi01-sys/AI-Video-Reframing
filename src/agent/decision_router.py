import math

from .dynamic_schema import get_eligible_object_ids
from .precondition_checker import check_preconditions


class DecisionRouter:

    def __init__(self, min_score_margin=0.05):

        if (
            isinstance(min_score_margin, bool)
            or not isinstance(min_score_margin, (int, float))
            or not math.isfinite(min_score_margin)
            or not 0 < min_score_margin <= 1
        ):
            raise ValueError("Invalid score margin.")

        self.min_score_margin = min_score_margin

    @staticmethod
    def build_decision(
        context,
        route,
        status,
        reason,
        selected_objects=None,
        alternatives=None
    ):

        return {
            "scene_id": context["scene_id"],
            "instruction": context["intent"]["original_instruction"],
            "route": route,
            "decision_status": status,
            "reason": reason,
            "selected_objects": list(selected_objects or []),
            "allowed_alternatives": list(alternatives or []),
            "llm_required": route == "llm",
            "attribute_verified": False,
            "physical_identity_verified": False,
            "execution_feasibility": "pending"
        }

    @staticmethod
    def validate_score(score):

        if score is None:
            return

        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
            or not 0 <= score <= 1
        ):
            raise ValueError("Invalid subject score.")

    @staticmethod
    def validate_evidence(context, evidence):

        if evidence is None:
            return

        if evidence.get("scene_id") != context["scene_id"]:
            raise ValueError("Evidence belongs to another scene.")

        instruction = context["intent"]["original_instruction"]

        if evidence.get("instruction") != instruction:
            raise ValueError("Evidence belongs to another instruction.")

    def route(
        self,
        context,
        ranking_result,
        selection_result=None,
        semantic_result=None
    ):

        intent = context["intent"]

        mode = intent["subject_mode"]
        category = intent["target_category"]
        requested_count = intent["subject_count"]

        eligible_ids = set(
            get_eligible_object_ids(context)
        )

        # Verify evidence provenance.

        for evidence in (
            ranking_result,
            selection_result,
            semantic_result
        ):
            self.validate_evidence(context, evidence)

        # Step 1: Deterministic preconditions.

        precondition = check_preconditions(context)

        if not precondition["proceed"]:

            return self.build_decision(
                context,
                route="deterministic",
                status=precondition["status"],
                reason=precondition["reason"]
            )

        # Step 2: Entire-scene preservation.

        if (
            intent["preserve_context"]
            and category == "any"
            and mode in ("all", "auto")
            and requested_count is None
        ):

            return self.build_decision(
                context,
                route="deterministic",
                status="preserve_context",
                reason="Entire-scene preservation requested."
            )

        # Step 3: Specific attributes remain unverified.

        if mode == "specific":

            return self.build_decision(
                context,
                route="deterministic",
                status="insufficient_evidence",
                reason="Specific attributes are not independently verified."
            )

        # Step 4: Missing or omitted evidence.

        if context.get("omitted_object_count", 0) > 0:

            return self.build_decision(
                context,
                route="deterministic",
                status="insufficient_evidence",
                reason="Some candidate evidence was omitted."
            )

        # Step 5: Multi-subject requests.

        if (
            mode == "multiple"
            or (
                requested_count is not None
                and requested_count > 1
            )
        ):

            return self.route_multiple(
                context,
                selection_result,
                eligible_ids
            )

        # Step 6: Defer unresolved subject modes.

        if mode == "all":

            return self.build_decision(
                context,
                route="deterministic",
                status="deferred",
                reason="All-subject planning requires further group reasoning."
            )

        # Step 7: Generic single-subject reasoning.

        return self.route_single(
            context,
            ranking_result,
            semantic_result,
            eligible_ids
        )

    def route_single(
        self,
        context,
        ranking_result,
        semantic_result,
        eligible_ids
    ):

        candidates = ranking_result["ranked_candidates"]

        candidate_ids = [
            candidate["object_id"]
            for candidate in candidates
        ]

        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("Duplicate ranked candidates.")

        if set(candidate_ids) != eligible_ids:
            raise ValueError("Ranking and eligible candidates disagree.")

        # Validate all subject scores.

        for candidate in candidates:
            self.validate_score(candidate["subject_score"])

        if any(
            candidate["subject_score"] is None
            for candidate in candidates
        ):

            return self.build_decision(
                context,
                route="deterministic",
                status="insufficient_evidence",
                reason="Some eligible candidates cannot be scored."
            )

        if not candidates:

            return self.build_decision(
                context,
                route="deterministic",
                status="insufficient_evidence",
                reason="No scorable candidate is available."
            )

        candidates = sorted(
            candidates,
            key=lambda item: (
                -item["subject_score"],
                item["object_id"]
            )
        )

        # Semantic recommendations are advisory.
        # They do not verify physical identity.

        semantic_id = None

        if semantic_result is not None:

            if (
                semantic_result["matching_status"]
                == "supported_match"
            ):

                semantic_id = semantic_result[
                    "recommended_object_id"
                ]

                if semantic_id not in eligible_ids:
                    raise ValueError(
                        "Ineligible semantic recommendation."
                    )

        best = candidates[0]

        # One independently eligible generic subject.

        if len(candidates) == 1:

            return self.build_decision(
                context,
                route="deterministic",
                status="selected",
                reason="Only one eligible scorable subject.",
                selected_objects=[best["object_id"]]
            )

        second = candidates[1]

        margin = (
            best["subject_score"]
            - second["subject_score"]
        )

        semantic_conflict = (
            semantic_id is not None
            and semantic_id != best["object_id"]
        )

        # Clear leading candidate.

        if (
            margin >= self.min_score_margin
            and not semantic_conflict
        ):

            return self.build_decision(
                context,
                route="deterministic",
                status="selected",
                reason=f"Clear leading subject. Margin: {margin:.4f}",
                selected_objects=[best["object_id"]]
            )

        # Restrict the LLM to competitive candidates.

        alternatives = []

        for candidate in candidates:

            score_difference = (
                best["subject_score"]
                - candidate["subject_score"]
            )

            if (
                score_difference <= self.min_score_margin
                or candidate["object_id"] == semantic_id
            ):

                alternatives.append(
                    [candidate["object_id"]]
                )

        return self.build_decision(
            context,
            route="llm",
            status="pending_llm",
            reason="Competitive or conflicting subject evidence.",
            alternatives=alternatives
        )

    def route_multiple(
        self,
        context,
        selection_result,
        eligible_ids
    ):

        if selection_result is None:

            return self.build_decision(
                context,
                route="deterministic",
                status="insufficient_evidence",
                reason="Multi-subject evidence is unavailable."
            )

        if selection_result["selection_status"] != "selected":

            return self.build_decision(
                context,
                route="deterministic",
                status="insufficient_evidence",
                reason="No validated subject group is available."
            )

        selected = selection_result["selected_objects"]

        required_count = selection_result[
            "required_subject_count"
        ]

        requested_count = context["intent"]["subject_count"]

        if (
            type(required_count) is not int
            or required_count < 2
            or len(selected) != required_count
            or len(selected) != len(set(selected))
            or not set(selected).issubset(eligible_ids)
            or (
                requested_count is not None
                and requested_count != required_count
            )
        ):
            raise ValueError("Invalid multi-subject selection.")

        if selection_result["valid_combination_count"] < 1:
            raise ValueError("No valid group supports the selection.")

        # Reuse the independently evaluated best group.
        # Group-level LLM alternatives will be added in 9.6.6.2.

        return self.build_decision(
            context,
            route="deterministic",
            status="selected",
            reason="Reusing the validated multi-subject group.",
            selected_objects=selected
        )