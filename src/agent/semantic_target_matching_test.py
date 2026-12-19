
import json
import math
import time

from pathlib import Path
from copy import deepcopy
from collections import Counter

from .context_builder import ContextBuilder
from .intent_schema import UserIntent
from .dynamic_schema import get_eligible_object_ids

from .semantic_target_matcher import (
    SemanticTargetMatcher
)

OUTPUT_PATH = Path(
    "output/semantic_target_matching_test.json"
)

THRESHOLD_CONFIGURATIONS = {
    "default": {
        "min_similarity": 0.20,
        "min_margin": 0.03,
        "min_observations": 2
    },

    "relaxed": {
        "min_similarity": 0.15,
        "min_margin": 0.01,
        "min_observations": 1
    },

    "strict": {
        "min_similarity": 0.25,
        "min_margin": 0.05,
        "min_observations": 3
    }
}

# ==============================================
# 1. DEFINE TEST INTENTS
# ==============================================

TEST_INTENTS = {

    "person": UserIntent(
        original_instruction="Focus on a person.",
        target_description="a person",
        target_category="person",
        subject_mode="single",
        subject_count=1,
        semantic_query="a person"
    ),

    "phone_person": UserIntent(
        original_instruction=(
            "Focus on the person holding a mobile phone."
        ),
        target_description=(
            "a person holding a mobile phone"
        ),
        target_category="person",
        subject_mode="specific",
        subject_count=1,
        semantic_query=(
            "a person holding a mobile phone"
        )
    ),

    "sitting_person": UserIntent(
        original_instruction=(
            "Focus on the person sitting on a bench."
        ),
        target_description=(
            "a person sitting on a bench"
        ),
        target_category="person",
        subject_mode="specific",
        subject_count=1,
        semantic_query=(
            "a person sitting on a bench"
        )
    ),

    "standing_person": UserIntent(
        original_instruction=(
            "Focus on the person standing."
        ),
        target_description="a person standing",
        target_category="person",
        subject_mode="specific",
        subject_count=1,
        semantic_query="a person standing"
    ),

    "bench": UserIntent(
        original_instruction="Focus on a bench.",
        target_description="a bench",
        target_category="bench",
        subject_mode="single",
        subject_count=1,
        semantic_query="a bench"
    ),

    "chair": UserIntent(
        original_instruction="Focus on a chair.",
        target_description="a chair",
        target_category="chair",
        subject_mode="single",
        subject_count=1,
        semantic_query="a chair"
    ),

    "red_shirt": UserIntent(
        original_instruction=(
            "Focus on the person wearing a red shirt."
        ),
        target_description=(
            "a person wearing a red shirt"
        ),
        target_category="person",
        subject_mode="specific",
        subject_count=1,
        semantic_query=(
            "a person wearing a red shirt"
        )
    ),

    "entire_scene": UserIntent(
        original_instruction=(
            "Preserve the entire scene."
        ),
        target_description="entire scene",
        target_category="any",
        subject_mode="all",
        preserve_context=True
    ),

    "multiple_people": UserIntent(
        original_instruction=(
            "Keep both people visible."
        ),
        target_description="both people",
        target_category="person",
        subject_mode="multiple",
        subject_count=2,
        semantic_query="a person"
    )
}

# ==============================================
# 2. VALIDATE MATCHING RESULTS
# ==============================================

def evaluate_result(context, result):

    eligible_ids = set(
        get_eligible_object_ids(context)
    )

    recommendation = result[
        "recommended_object_id"
    ]

    ranked = result["ranked_candidates"]

    observed = [
        candidate
        for candidate in ranked
        if candidate["evidence_available"]
    ]

    qualified = [
        candidate
        for candidate in ranked
        if candidate["passes_semantic_threshold"]
    ]

    status = result["matching_status"]

    thresholds = result["thresholds"]

    checks = {
        "scene_id_preserved": (
            result["scene_id"]
            == context["scene_id"]
        ),

        "query_preserved": (
            result["semantic_query"]
            == context.get("semantic_query")
        ),

        "query_status_preserved": (
            result["semantic_query_status"]
            == context.get("semantic_query_status")
        ),

        "eligible_count_correct": (
            result["eligible_candidate_count"]
            == len(eligible_ids)
        ),

        "recommendation_eligible": (
            recommendation is None
            or recommendation in eligible_ids
        ),

        "ranked_candidates_eligible": all(
            candidate["object_id"] in eligible_ids
            for candidate in ranked
        ),

        "unique_ranked_candidates": (
            len(ranked)
            == len({
                candidate["object_id"]
                for candidate in ranked
            })
        ),

        "evaluated_count_correct": (
            result["evaluated_candidate_count"]
            == len(ranked)
        ),

        "observed_count_correct": (
            result["observed_candidate_count"]
            == len(observed)
        ),

        "qualified_count_correct": (
            result["qualified_candidate_count"]
            == len(qualified)
        ),

        "qualified_ids_correct": (
            result["qualified_object_ids"]
            == [
                candidate["object_id"]
                for candidate in qualified
            ]
        ),

        "similarity_range_valid": all(
            candidate["semantic_similarity"] is None
            or -1 <= candidate["semantic_similarity"] <= 1
            for candidate in ranked
        ),

        "observed_scores_descending": (
            [
                candidate["semantic_similarity"]
                for candidate in observed
            ]
            ==
            sorted(
                [
                    candidate["semantic_similarity"]
                    for candidate in observed
                ],
                reverse=True
            )
        ),

        "recommendation_status_consistent": (
            (recommendation is not None)
            == (status == "supported_match")
        ),

        "attribute_not_falsely_verified": (
            result["attribute_verified"] is False
        ),

        "physical_identity_not_claimed": (
            result["physical_identity_verified"]
            is False
        ),

        "execution_feasibility_pending": (
            result["execution_feasibility"]
            == "pending"
        ),

        "final_selection_pending": (
            result["final_subject_selection_status"]
            == "pending"
        ),

        "zero_model_calls": (
            result["llm_calls"] == 0
            and result["new_model_inference_calls"] == 0
        )
    }

    if context.get("semantic_query_status") == "uncached":

        checks["uncached_query_abstention"] = (
            status == "uncached_query"
            and recommendation is None
        )

    if context.get("semantic_query_status") == "not_requested":

        checks["unrequested_query_skipped"] = (
            status == "not_required"
        )

    if observed:

        checks["best_observed_candidate_correct"] = (
            result["best_observed_candidate_id"]
            == observed[0]["object_id"]
        )

        checks["best_similarity_correct"] = (
            result["best_similarity"]
            == observed[0]["semantic_similarity"]
        )

    if len(observed) >= 2:

        expected_margin = (
            observed[0]["semantic_similarity"]
            - observed[1]["semantic_similarity"]
        )

        checks["margin_correct"] = math.isclose(
            result["similarity_margin"],
            expected_margin,
            abs_tol=1e-12
        )

    else:

        checks["margin_unavailable_when_required"] = (
            result["similarity_margin"] is None
        )

    if status == "supported_match":

        checks["absolute_threshold_satisfied"] = (
            result["best_similarity"]
            >= thresholds["min_similarity"]
        )

        checks["complete_candidate_evidence"] = (
            result["sufficiently_observed_count"]
            == result["eligible_candidate_count"]
        )

        checks["margin_threshold_satisfied"] = (
            result["similarity_margin"] is None
            or (
                result["similarity_margin"] > 1e-12
                and result["similarity_margin"] + 1e-12
                >= thresholds["min_margin"]
            )
        )

        checks["recommended_best_candidate"] = (
            recommendation
            == result["best_observed_candidate_id"]
        )

        checks["recommendation_qualified"] = (
            recommendation
            in result["qualified_object_ids"]
        )

        checks["no_omitted_candidates"] = (
            result["omitted_object_count"] == 0
        )

        checks["single_target_recommendation"] = (
            context["intent"]["subject_mode"]
            not in ("multiple", "all")

            and (
                context["intent"].get("subject_count")
                is None

                or context["intent"]["subject_count"] == 1
            )
        )

    return checks

# ==============================================
# 3. SYNTHETIC CONTEXT GENERATION
# ==============================================

def make_context(
    scores,
    observations=None,
    query_status="cached",
    subject_mode="specific",
    subject_count=1
):

    if observations is None:

        observations = {
            object_id: 3
            for object_id in scores
        }

    objects = []

    for object_id, score in scores.items():

        objects.append({
            "object_id": object_id,

            "label": "person",

            "category_match": True,

            "retained_by_importance_filter": True,

            "semantic_similarity": score,

            "semantic_observation_count":
                observations.get(object_id, 0),

            "visual_importance": 0.8
        })

    return {
        "scene_id": 1,

        "intent": {
            "original_instruction":
                "Focus on the requested person.",

            "target_category": "person",

            "subject_mode": subject_mode,

            "subject_count": subject_count
        },

        "semantic_query": (
            None
            if query_status == "not_requested"
            else "a person holding a mobile phone"
        ),

        "semantic_query_status": query_status,

        "target_evidence_status": (
            "candidate_available"
            if objects
            else "no_matching_evidence"
        ),

        "objects": objects,

        "attribute_verified": False,

        "omitted_object_count": 0
    }

# ==============================================
# 4. SYNTHETIC EDGE-CASE TESTS
# ==============================================

def run_edge_case_tests(matcher):

    results = []

    def test(
        name,
        context,
        expected_status,
        expected_id=None
    ):

        original = deepcopy(context)

        result = matcher.match_from_context(
            context
        )

        passed = (
            result["matching_status"]
            == expected_status

            and result["recommended_object_id"]
            == expected_id

            and result["attribute_verified"] is False

            and context == original
        )

        results.append({
            "name": name,

            "expected_status": expected_status,

            "actual_status": result[
                "matching_status"
            ],

            "expected_object_id": expected_id,

            "actual_object_id": result[
                "recommended_object_id"
            ],

            "passed": passed
        })

    # 1. Clear semantic match

    test(
        "clear_semantic_match",
        make_context({"A": 0.32, "B": 0.21}),
        "supported_match",
        "A"
    )

    # 2. Weak absolute similarity

    test(
        "weak_absolute_similarity",
        make_context({"A": 0.15, "B": 0.10}),
        "weak_match"
    )

    # 3. Ambiguous semantic evidence

    test(
        "ambiguous_similarity",
        make_context({"A": 0.28, "B": 0.27}),
        "ambiguous_match"
    )

    # 4. Identical similarities

    test(
        "identical_similarity",
        make_context({"A": 0.30, "B": 0.30}),
        "ambiguous_match"
    )

    # 5. Uncached semantic query

    test(
        "uncached_query",
        make_context(
            {"A": None},
            query_status="uncached"
        ),
        "uncached_query"
    )

    # 6. No semantic query

    test(
        "no_query_requested",
        make_context(
            {"A": None},
            query_status="not_requested"
        ),
        "not_required"
    )

    # 7. Empty candidate set

    test(
        "empty_candidate_set",
        make_context({}),
        "no_eligible_candidate"
    )

    # 8. All semantic evidence missing

    test(
        "all_semantic_evidence_missing",
        make_context({"A": None, "B": None}),
        "missing_evidence"
    )

    # 9. Missing competing candidate evidence

    test(
        "incomplete_competing_evidence",
        make_context({"A": 0.35, "B": None}),
        "incomplete_evidence"
    )

    # 10. Insufficient observations

    test(
        "insufficient_observations",
        make_context(
            {"A": 0.35},
            {"A": 1}
        ),
        "insufficient_observations"
    )

    # 11. Strongest candidate insufficiently observed

    test(
        "best_candidate_insufficiently_observed",
        make_context(
            {"A": 0.35, "B": 0.25},
            {"A": 1, "B": 3}
        ),
        "insufficient_observations"
    )

    # 12. Single candidate with strong evidence

    test(
        "single_candidate_supported",
        make_context({"A": 0.35}),
        "supported_match",
        "A"
    )

    # 13. Exact similarity threshold

    test(
        "similarity_threshold_boundary",
        make_context({"A": 0.20}),
        "supported_match",
        "A"
    )

    # 14. Exact margin threshold

    test(
        "margin_threshold_boundary",
        make_context({"A": 0.30, "B": 0.27}),
        "supported_match",
        "A"
    )

    # 15. Negative cosine similarities

    test(
        "negative_similarity",
        make_context({"A": -0.10, "B": -0.50}),
        "weak_match"
    )

    # 16. Multiple-subject request

    test(
        "multiple_subject_request",
        make_context(
            {"A": 0.35, "B": 0.25},
            subject_mode="multiple",
            subject_count=2
        ),
        "group_reasoning_required"
    )

    # 17. Context compression uncertainty

    omitted = make_context({"A": 0.35})

    omitted["omitted_object_count"] = 1

    test(
        "omitted_candidate_uncertainty",
        omitted,
        "incomplete_evidence"
    )

    # 18. Rejected track must not become target

    rejected = make_context({
        "A": 0.25,
        "B": 0.90
    })

    rejected["objects"][1][
        "retained_by_importance_filter"
    ] = False

    test(
        "rejected_track_excluded",
        rejected,
        "supported_match",
        "A"
    )

    # 19. Category mismatch must be excluded

    mismatch = make_context({
        "A": 0.25,
        "B": 0.90
    })

    mismatch["objects"][1][
        "category_match"
    ] = False

    test(
        "category_mismatch_excluded",
        mismatch,
        "supported_match",
        "A"
    )

    # 20-24. Invalid similarity values

    for name, value in [
        ("similarity_above_range", 1.1),
        ("similarity_below_range", -1.1),
        ("nan_similarity", float("nan")),
        ("infinite_similarity", float("inf")),
        ("boolean_similarity", True)
    ]:

        try:

            matcher.match_from_context(
                make_context({"A": value})
            )

            passed = False

        except ValueError:

            passed = True

        results.append({
            "name": name,
            "passed": passed
        })

    # 25. Invalid observation count

    try:

        matcher.match_from_context(
            make_context(
                {"A": 0.30},
                {"A": -1}
            )
        )

        passed = False

    except ValueError:

        passed = True

    results.append({
        "name": "negative_observation_count",
        "passed": passed
    })

    # 26. Duplicate object IDs

    duplicate = make_context({"A": 0.30})

    duplicate["objects"].append(
        deepcopy(duplicate["objects"][0])
    )

    try:

        matcher.match_from_context(duplicate)

        passed = False

    except ValueError:

        passed = True

    results.append({
        "name": "duplicate_object_ids",
        "passed": passed
    })

    # 27. Deterministic ranking

    context = make_context({
        "A": 0.35,
        "B": 0.25
    })

    first = matcher.match_from_context(context)

    context["objects"].reverse()

    second = matcher.match_from_context(context)

    results.append({
        "name": "deterministic_semantic_ranking",

        "passed": (
            first == second
        )
    })

    # 28. Invalid threshold configuration

    invalid_thresholds = deepcopy(
        THRESHOLD_CONFIGURATIONS["default"]
    )

    invalid_thresholds["min_observations"] = 0

    try:

        SemanticTargetMatcher(
            matcher.context_builder,
            invalid_thresholds
        )

        passed = False

    except ValueError:

        passed = True

    results.append({
        "name": "invalid_threshold_configuration",
        "passed": passed
    })

    return results

# ==============================================
# 5. DATASET BENCHMARK
# ==============================================

def run_benchmark():

    benchmark_start = time.perf_counter()

    builder = ContextBuilder()

    scene_ids = sorted(builder.scenes)

    contexts = []

    context_times = []

    # Build each context once and reuse it
    # across all threshold configurations.

    for intent_name, intent in TEST_INTENTS.items():

        for scene_id in scene_ids:

            start = time.perf_counter()

            context = builder.build_scene_context(
                scene_id,
                intent
            )

            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000

            context_times.append(elapsed_ms)

            contexts.append({
                "test_id": (
                    f"{intent_name}_scene_{scene_id}"
                ),

                "intent_name": intent_name,

                "scene_id": scene_id,

                "context": context
            })

    results = []

    default_results = []

    configuration_summary = {}

    matching_times = []

    total_checks = 0

    passed_checks = 0

    supported_sets = {}

    baseline_decisions = {}

    for config_name, thresholds in (
        THRESHOLD_CONFIGURATIONS.items()
    ):

        matcher = SemanticTargetMatcher(
            builder,
            thresholds
        )

        statuses = Counter()

        intent_statuses = {}

        supported_ids = set()

        config_times = []

        passed_tests = 0

        changed_decisions = 0

        for record in contexts:

            context = record["context"]

            original = deepcopy(context)

            start = time.perf_counter()

            result = matcher.match_from_context(
                context
            )

            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000

            config_times.append(elapsed_ms)

            matching_times.append(elapsed_ms)

            checks = evaluate_result(
                context,
                result
            )

            checks["input_context_unchanged"] = (
                context == original
            )

            reversed_context = deepcopy(context)

            reversed_context["objects"].reverse()

            repeated = matcher.match_from_context(
                reversed_context
            )

            checks["deterministic_matching"] = (
                repeated == result
            )

            passed = all(checks.values())

            total_checks += len(checks)

            passed_checks += sum(checks.values())

            passed_tests += int(passed)

            status = result["matching_status"]

            statuses[status] += 1

            intent_name = record["intent_name"]

            if intent_name not in intent_statuses:

                intent_statuses[intent_name] = (
                    Counter()
                )

            intent_statuses[intent_name][status] += 1

            test_id = record["test_id"]

            recommendation = result[
                "recommended_object_id"
            ]

            decision = (status, recommendation)

            if status == "supported_match":

                supported_ids.add(
                    (test_id, recommendation)
                )

            if config_name == "default":

                baseline_decisions[test_id] = decision

            elif baseline_decisions[test_id] != decision:

                changed_decisions += 1

            entry = {
                "test_id": test_id,

                "intent_name": intent_name,

                "scene_id": record["scene_id"],

                "configuration": config_name,

                "matching_time_ms": elapsed_ms,

                "test_passed": passed,

                "checks": checks,

                "matching_result": result
            }

            results.append(entry)

            if config_name == "default":

                default_results.append(entry)

            if not passed:

                print(
                    "[FAIL]",
                    config_name,
                    test_id,
                    [
                        name
                        for name, value in checks.items()
                        if not value
                    ]
                )

        supported_sets[config_name] = supported_ids

        configuration_summary[config_name] = {
            "total_tests": len(contexts),

            "passed_tests": passed_tests,

            "matching_status_distribution":
                dict(statuses),

            "intent_status_distribution": {
                name: dict(counts)
                for name, counts
                in intent_statuses.items()
            },

            "supported_matches":
                statuses["supported_match"],

            "requests_without_recommendation": (
                len(contexts)
                - statuses["supported_match"]
            ),

            "changed_decisions_vs_default": (
                None
                if config_name == "default"
                else changed_decisions
            ),

            "average_matching_ms": (
                sum(config_times)
                / len(config_times)
            )
        }

        print(
            f"[{config_name}] "
            f"Passed: {passed_tests}/{len(contexts)} | "
            f"Supported: {statuses['supported_match']}"
        )

    # ==========================================
    # 6. THRESHOLD MONOTONICITY
    # ==========================================

    monotonicity = {
        "strict_subset_of_default": (
            supported_sets["strict"]
            <= supported_sets["default"]
        ),

        "default_subset_of_relaxed": (
            supported_sets["default"]
            <= supported_sets["relaxed"]
        )
    }

    # ==========================================
    # 7. EDGE-CASE BENCHMARK
    # ==========================================

    default_matcher = SemanticTargetMatcher(
        builder,
        THRESHOLD_CONFIGURATIONS["default"]
    )

    edge_results = run_edge_case_tests(
        default_matcher
    )

    edge_passed = sum(
        result["passed"]
        for result in edge_results
    )

    # ==========================================
    # 8. DATASET REFERENCE TESTS
    # ==========================================

    reference_results = []

    for record in default_results:

        intent_name = record["intent_name"]

        result = record["matching_result"]

        if intent_name == "red_shirt":

            expected = "uncached_query"

        elif intent_name == "entire_scene":

            expected = "not_required"

        elif intent_name == "chair":

            expected = "no_eligible_candidate"

        else:

            continue

        reference_results.append({
            "test_id": record["test_id"],

            "expected_status": expected,

            "actual_status":
                result["matching_status"],

            "passed": (
                result["matching_status"] == expected
            )
        })

    reference_passed = sum(
        result["passed"]
        for result in reference_results
    )

    # ==========================================
    # 9. BENCHMARK SUMMARY
    # ==========================================

    passed_experiments = sum(
        result["test_passed"]
        for result in results
    )

    summary = {
        "total_scenes": len(scene_ids),

        "total_test_intents": len(TEST_INTENTS),

        "total_unique_contexts": len(contexts),

        "total_threshold_configurations":
            len(THRESHOLD_CONFIGURATIONS),

        "total_matching_experiments":
            len(results),

        "passed_matching_experiments":
            passed_experiments,

        "failed_matching_experiments": (
            len(results) - passed_experiments
        ),

        "matching_test_pass_percent": (
            passed_experiments
            / len(results) * 100
        ),

        "total_individual_checks": total_checks,

        "passed_individual_checks": passed_checks,

        "total_edge_case_tests":
            len(edge_results),

        "passed_edge_case_tests":
            edge_passed,

        "failed_edge_case_tests": (
            len(edge_results) - edge_passed
        ),

        "total_reference_tests":
            len(reference_results),

        "passed_reference_tests":
            reference_passed,

        "failed_reference_tests": (
            len(reference_results)
            - reference_passed
        ),

        "threshold_monotonicity_checks":
            monotonicity,

        "configuration_summary":
            configuration_summary,

        "average_context_build_time_ms": (
            sum(context_times)
            / len(context_times)
        ),

        "average_matching_time_ms": (
            sum(matching_times)
            / len(matching_times)
        ),

        "maximum_matching_time_ms":
            max(matching_times),

        "verified_attributes": 0,

        "llm_calls": 0,

        "new_model_inference_calls": 0,

        "total_benchmark_time": (
            time.perf_counter() - benchmark_start
        )
    }

    report = {
        "summary": summary,

        "threshold_configurations":
            THRESHOLD_CONFIGURATIONS,

        "edge_case_results":
            edge_results,

        "reference_results":
            reference_results,

        "default_matching_results":
            default_results,

        "results":
            results,

        "limitations": [
            "Similarity thresholds are heuristic.",

            "CLIP similarity is not calibrated "
            "attribute confidence.",

            "Cached observations may be sparse.",

            "Uncached queries require future inference.",

            "Recommendations do not override "
            "existing planning preconditions.",

            "Reference tests verify metadata behaviour, "
            "not independent semantic ground truth."
        ]
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    print("\n" + "=" * 60)

    print("SEMANTIC TARGET MATCHING BENCHMARK")

    print("=" * 60)

    print(json.dumps(summary, indent=4))

    print("\nReport saved:", OUTPUT_PATH)

if __name__ == "__main__":

    run_benchmark()