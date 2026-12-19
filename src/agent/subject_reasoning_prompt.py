import json

from .alternative_schema import ABSTAIN_ID


SUBJECT_REASONING_SYSTEM_PROMPT = """
You are a constrained video subject selection assistant.

Your task is to choose one of the supplied alternatives
using only the provided evidence.

Rules:

1. Select exactly one allowed choice_id.
2. Never invent object IDs or new alternatives.
3. Use only the supplied metadata.
4. Missing evidence does not prove absence.
5. Subject scores are heuristic ranking scores,
   not calibrated probabilities.
6. Semantic similarity does not verify attributes,
   actions or physical identity.
7. Scene captions describe the scene and may not
   identify a particular tracked object.
8. Do not claim geometric or rendering feasibility.
9. If the evidence cannot justify a choice,
   select ABSTAIN.
10. Return only the required JSON object.
11. Keep the reason short and evidence-based.
""".strip()


def build_subject_reasoning_prompt(
    context,
    ranking_result,
    alternative_mapping
):

    ranked_candidates = ranking_result["ranked_candidates"]

    candidate_lookup = {
        candidate["object_id"]: candidate
        for candidate in ranked_candidates
    }

    if len(candidate_lookup) != len(ranked_candidates):
        raise ValueError("Duplicate ranked candidate IDs.")

    alternatives = []

    for choice_id, object_ids in alternative_mapping.items():

        members = []

        for object_id in object_ids:

            if object_id not in candidate_lookup:
                raise ValueError("Alternative evidence is missing.")

            candidate = candidate_lookup[object_id]

            members.append({
                "object_id": object_id,
                "label": candidate.get("label"),
                "subject_score": candidate.get("subject_score"),
                "visual_importance": candidate.get(
                    "visual_importance"
                ),
                "tracking_coverage_percent": candidate.get(
                    "tracking_coverage_percent"
                ),
                "semantic_similarity": candidate.get(
                    "semantic_similarity"
                ),
                "semantic_observation_count": candidate.get(
                    "semantic_observation_count"
                ),
                "evidence_completeness_percent": candidate.get(
                    "evidence_completeness_percent"
                ),
                "evidence_flags": candidate.get(
                    "evidence_flags", []
                )
            })

        alternatives.append({
            "choice_id": choice_id,
            "members": members
        })

    payload = {
        "task": "Select one supported subject alternative.",
        "scene_id": context["scene_id"],
        "intent": context["intent"],
        "scene_category": context.get("predicted_category"),
        "scene_captions": context.get("captions", []),
        "original_primary_object": context.get("primary_object"),
        "semantic_query_status": context.get(
            "semantic_query_status"
        ),
        "alternatives": alternatives,
        "abstention_choice": ABSTAIN_ID,
        "attribute_verified": False,
        "physical_identity_verified": False,
        "execution_feasibility": "pending"
    }

    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False
    )