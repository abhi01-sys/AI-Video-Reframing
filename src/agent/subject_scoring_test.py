
import json
import math
import time

from pathlib import Path
from copy import deepcopy
from collections import Counter

from .subject_scorer import SubjectScorer

INPUT_PATH = Path(
    "output/candidate_extraction_test.json"
)

OUTPUT_PATH = Path(
    "output/subject_scoring_test.json"
)

WEIGHT_CONFIGURATIONS = {

    "default": (0.45, 0.35, 0.20),

    "visual_dominant": (0.70, 0.20, 0.10),

    "tracking_dominant": (0.20, 0.70, 0.10),

    "semantic_dominant": (0.20, 0.20, 0.60),

    "visual_only": (1.00, 0.00, 0.00),

    "tracking_only": (0.00, 1.00, 0.00),

    "semantic_only": (0.00, 0.00, 1.00)
}

EXPECTED_PERSON_TOP_IDS = {

    1: "S1_ID2",
    2: "S2_ID1",
    3: "S3_ID1",
    4: "S4_ID1",
    5: "S5_ID1",
    6: "S6_ID1",
    7: "S7_ID2"
}

# ==================================================
# 1. LOAD PREVIOUS BENCHMARK
# ==================================================

def load_extraction_results():

    with INPUT_PATH.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        report = json.load(file)

    if report["summary"]["failed_tests"] != 0:

        raise ValueError(
            "Candidate extraction benchmark contains failures."
        )

    return report["results"]

def make_weights(values):

    return dict(zip(

        [
            "visual_importance",
            "tracking_coverage",
            "semantic_similarity"
        ],

        values
    ))

# ==================================================
# 2. VALIDATE RANKING RESULTS
# ==================================================

def evaluate_ranking(
    scorer,
    original,
    ranked,
    intent_name,
    configuration
):

    candidates = ranked["ranked_candidates"]

    original_ids = {

        candidate["object_id"]

        for candidate in original["candidates"]
    }

    ranked_ids = [

        candidate["object_id"]

        for candidate in candidates
    ]

    scorable = [

        candidate

        for candidate in candidates

        if candidate["subject_score"] is not None
    ]

    scores = [

        candidate["subject_score"]

        for candidate in scorable
    ]

    # Reverse input order to verify determinism
    reversed_input = deepcopy(original)

    reversed_input["candidates"].reverse()

    repeated = scorer.rank_candidates(
        reversed_input
    )

    repeated_ids = [

        candidate["object_id"]

        for candidate in repeated["ranked_candidates"]
    ]

    checks = {

        "candidate_ids_preserved": (
            set(ranked_ids) == original_ids
        ),

        "candidate_count_preserved": (
            len(ranked_ids)
            == len(original["candidates"])
        ),

        "no_duplicate_candidates": (
            len(ranked_ids) == len(set(ranked_ids))
        ),

        "score_range_valid": all(

            -1e-9 <= score <= 1 + 1e-9

            for score in scores
        ),

        "descending_score_order": (
            scores == sorted(scores, reverse=True)
        ),

        "effective_weights_normalized": all(

            math.isclose(
                sum(candidate["effective_weights"].values()),
                1.0,
                abs_tol=1e-9
            )

            for candidate in scorable
        ),

        "score_contributions_consistent": all(

            math.isclose(
                candidate["subject_score"],
                sum(
                    candidate[
                        "feature_contributions"
                    ].values()
                ),
                abs_tol=1e-9
            )

            for candidate in scorable
        ),

        "missing_features_not_used": all(

            candidate["normalized_features"][name]
            is not None

            for candidate in candidates

            for name in candidate["effective_weights"]
        ),

        "evidence_completeness_valid": all(

            candidate["evidence_completeness_percent"]
            is None

            or 0 <= candidate[
                "evidence_completeness_percent"
            ] <= 100

            for candidate in candidates
        ),

        "rank_sequence_valid": (

            [candidate["rank"] for candidate in scorable]

            == list(range(1, len(scorable) + 1))
        ),

        "unscorable_candidates_unranked": all(

            candidate["rank"] is None

            for candidate in candidates

            if candidate["subject_score"] is None
        ),

        "deterministic_ranking": (
            ranked_ids == repeated_ids
        ),

        "top_candidate_consistent": (

            ranked["top_ranked_candidate_id"]

            == (
                scorable[0]["object_id"]
                if scorable else None
            )
        ),

        "precondition_preserved": (
            ranked["precondition"]
            == original["precondition"]
        ),

        "attribute_verification_preserved": (
            ranked["attribute_verified"]
            == original["attribute_verified"]
        ),

        "no_premature_subject_selection": (

            ranked["final_subject_selection_status"]
            == "pending"

            and all(

                candidate["selection_status"]
                == "not_selected"

                for candidate in candidates
            )
        )
    }

    # Dataset-specific reference ranking
    if (
        configuration == "default"
        and intent_name == "single_person"
    ):

        checks["reference_top_candidate_match"] = (

            ranked["top_ranked_candidate_id"]

            == EXPECTED_PERSON_TOP_IDS[
                original["scene_id"]
            ]
        )

    # Independent numerical reference for Scene 5
    if (
        configuration == "default"
        and intent_name == "single_person"
        and original["scene_id"] == 5
    ):

        checks["reference_score_correct"] = (

            math.isclose(

                ranked["top_candidate_score"],

                0.774105,

                abs_tol=1e-9
            )
        )

    return {

        "total_checks":
            len(checks),

        "passed_checks":
            sum(checks.values()),

        "test_passed":
            all(checks.values()),

        "checks":
            checks
    }

# ==================================================
# 3. SYNTHETIC EDGE-CASE TESTS
# ==================================================

def run_edge_case_tests():

    scorer = SubjectScorer()

    base = {

        "object_id": "TEST_ID1",

        "visual_importance": 0.8,

        "tracking_coverage_percent": 100,

        "semantic_similarity": 0.2,

        "selection_status": "not_selected"
    }

    results = []

    def add_result(name, passed):

        results.append({

            "name": name,

            "passed": bool(passed)
        })

    # Complete evidence
    scored = scorer.score_candidate(base)

    add_result(

        "complete_evidence_score",

        math.isclose(
            scored["subject_score"],
            0.83,
            abs_tol=1e-9
        )
    )

    # Missing semantic evidence
    candidate = deepcopy(base)

    candidate["semantic_similarity"] = None

    scored = scorer.score_candidate(candidate)

    add_result(

        "missing_semantic_redistribution",

        math.isclose(
            scored["subject_score"],
            0.8875,
            abs_tol=1e-9
        )

        and scored[
            "evidence_completeness_percent"
        ] == 80
    )

    # Missing all evidence
    candidate = deepcopy(base)

    candidate["visual_importance"] = None

    candidate["tracking_coverage_percent"] = None

    candidate["semantic_similarity"] = None

    scored = scorer.score_candidate(candidate)

    add_result(

        "all_evidence_missing",

        scored["subject_score"] is None

        and scored["scoring_status"] == "unscorable"
    )

    # Semantic similarity was not requested
    candidate = deepcopy(base)

    candidate["semantic_similarity"] = None

    scored = scorer.score_candidate(
        candidate,
        semantic_requested=False
    )

    add_result(

        "semantic_not_requested",

        scored["evidence_completeness_percent"] == 100

        and not scored["missing_scoring_features"]
    )

    # Semantic-only scoring with missing evidence
    semantic_scorer = SubjectScorer(

        make_weights((0, 0, 1))
    )

    scored = semantic_scorer.score_candidate(
        candidate
    )

    add_result(

        "semantic_only_missing_evidence",

        scored["subject_score"] is None
    )

    # Test normalization boundaries
    candidate = deepcopy(base)

    candidate["semantic_similarity"] = -1

    scored = scorer.score_candidate(candidate)

    add_result(

        "minimum_cosine_similarity",

        scored["normalized_features"][
            "semantic_similarity"
        ] == 0
    )

    candidate["semantic_similarity"] = 1

    scored = scorer.score_candidate(candidate)

    add_result(

        "maximum_cosine_similarity",

        scored["normalized_features"][
            "semantic_similarity"
        ] == 1
    )

    # Invalid feature values
    invalid_features = [

        ("visual_importance", -0.1),

        ("visual_importance", 1.1),

        ("tracking_coverage_percent", 101),

        ("semantic_similarity", 1.5),

        ("semantic_similarity", float("nan")),

        ("visual_importance", float("inf")),

        ("visual_importance", True)
    ]

    for name, value in invalid_features:

        candidate = deepcopy(base)

        candidate[name] = value

        try:

            scorer.score_candidate(candidate)

            passed = False

        except ValueError:

            passed = True

        add_result(
            f"reject_{name}_{value}",
            passed
        )

    # Invalid weight configurations
    invalid_weights = [

        (0, 0, 0),

        (-1, 1, 1),

        (float("nan"), 1, 1)
    ]

    for values in invalid_weights:

        try:

            SubjectScorer(make_weights(values))

            passed = False

        except ValueError:

            passed = True

        add_result(
            f"reject_weights_{values}",
            passed
        )

    # Deterministic tie-breaking
    candidate_a = deepcopy(base)

    candidate_b = deepcopy(base)

    candidate_a["object_id"] = "A"

    candidate_b["object_id"] = "B"

    tied_candidates = [

        scorer.score_candidate(candidate_b),

        scorer.score_candidate(candidate_a)
    ]

    tied_candidates.sort(
        key=scorer.ranking_key
    )

    add_result(

        "deterministic_equal_score_tie",

        tied_candidates[0]["object_id"] == "A"
    )

    return results

# ==================================================
# 4. WEIGHT SENSITIVITY BENCHMARK
# ==================================================

def run_benchmark():

    start = time.perf_counter()

    extraction_results = load_extraction_results()

    results = []

    configuration_summary = {}

    default_top_ids = {}

    default_ranked_results = []

    total_checks = 0

    passed_checks = 0

    scoring_times = []

    for configuration, values in (
        WEIGHT_CONFIGURATIONS.items()
    ):

        scorer = SubjectScorer(
            make_weights(values)
        )

        stats = {

            "total_tests": 0,

            "passed_tests": 0,

            "scorable_candidate_instances": 0,

            "unscorable_candidate_instances": 0,

            "comparable_top_candidates": 0,

            "unchanged_top_candidates": 0,

            "changed_top_candidates": 0,

            "lost_top_candidates": 0,

            "gained_top_candidates": 0,

            "both_without_top_candidate": 0
        }

        for record in extraction_results:

            original = record["extraction_result"]

            original_copy = deepcopy(original)

            intent_name = record["intent_name"]

            test_id = record["test_id"]

            scoring_start = time.perf_counter()

            ranked = scorer.rank_candidates(
                original
            )

            scoring_time = (
                time.perf_counter() - scoring_start
            )

            scoring_times.append(scoring_time)

            evaluation = evaluate_ranking(

                scorer,

                original,

                ranked,

                intent_name,

                configuration
            )

            evaluation["checks"][
                "original_input_unchanged"
            ] = original == original_copy

            evaluation["total_checks"] = len(
                evaluation["checks"]
            )

            evaluation["passed_checks"] = sum(
                evaluation["checks"].values()
            )

            evaluation["test_passed"] = all(
                evaluation["checks"].values()
            )

            total_checks += evaluation["total_checks"]

            passed_checks += evaluation["passed_checks"]

            top_id = ranked["top_ranked_candidate_id"]

            if configuration == "default":

                default_top_ids[test_id] = top_id

                default_ranked_results.append({

                    "test_id": test_id,

                    "intent_name": intent_name,

                    "ranking_result": ranked
                })

            else:

                baseline_id = default_top_ids[test_id]

                if baseline_id is None and top_id is None:

                    stats[
                        "both_without_top_candidate"
                    ] += 1

                elif baseline_id is not None and top_id is None:

                    stats["lost_top_candidates"] += 1

                elif baseline_id is None and top_id is not None:

                    stats["gained_top_candidates"] += 1

                else:

                    stats[
                        "comparable_top_candidates"
                    ] += 1

                    if baseline_id == top_id:

                        stats[
                            "unchanged_top_candidates"
                        ] += 1

                    else:

                        stats[
                            "changed_top_candidates"
                        ] += 1

            stats["total_tests"] += 1

            stats["passed_tests"] += int(
                evaluation["test_passed"]
            )

            stats["scorable_candidate_instances"] += (
                ranked["scorable_candidate_count"]
            )

            stats["unscorable_candidate_instances"] += (
                ranked["unscorable_candidate_count"]
            )

            results.append({

                "test_id": test_id,

                "configuration": configuration,

                "intent_name": intent_name,

                "scene_id": original["scene_id"],

                "top_ranked_candidate_id": top_id,

                "top_candidate_score":
                    ranked["top_candidate_score"],

                "top_two_score_margin":
                    ranked["top_two_score_margin"],

                "scoring_time_ms":
                    round(scoring_time * 1000, 6),

                "evaluation": evaluation,

                "ranked_candidates":
                    ranked["ranked_candidates"]
            })

            if not evaluation["test_passed"]:

                print(

                    "[FAIL]",

                    configuration,

                    intent_name,

                    original["scene_id"],

                    [

                        name

                        for name, passed
                        in evaluation["checks"].items()

                        if not passed
                    ]
                )

        comparable = stats[
            "comparable_top_candidates"
        ]

        stats["top_rank_stability_percent"] = round(

            stats["unchanged_top_candidates"]
            / comparable * 100,

            4

        ) if comparable else None

        configuration_summary[configuration] = stats

        print(

            f"[{configuration}] "

            f"Passed: {stats['passed_tests']}"

            f"/{stats['total_tests']} | "

            f"Changed top candidates: "

            f"{stats['changed_top_candidates']} | "

            f"Lost top candidates: "

            f"{stats['lost_top_candidates']}"
        )

    # ==============================================
    # 5. EDGE-CASE TESTING
    # ==============================================

    edge_results = run_edge_case_tests()

    edge_passed = sum(

        result["passed"]

        for result in edge_results
    )

    # ==============================================
    # 6. DEFAULT SCORING ANALYSIS
    # ==============================================

    scoring_statuses = Counter()

    top_scores = []

    for record in default_ranked_results:

        ranking = record["ranking_result"]

        for candidate in ranking["ranked_candidates"]:

            scoring_statuses[
                candidate["scoring_status"]
            ] += 1

        if ranking["top_candidate_score"] is not None:

            top_scores.append(
                ranking["top_candidate_score"]
            )

    # ==============================================
    # 7. BENCHMARK SUMMARY
    # ==============================================

    total_tests = len(results)

    passed_tests = sum(

        result["evaluation"]["test_passed"]

        for result in results
    )

    summary = {

        "total_extraction_results":
            len(extraction_results),

        "total_weight_configurations":
            len(WEIGHT_CONFIGURATIONS),

        "total_ranking_experiments":
            total_tests,

        "passed_ranking_experiments":
            passed_tests,

        "failed_ranking_experiments":
            total_tests - passed_tests,

        "ranking_test_pass_percent":
            round(passed_tests / total_tests * 100, 4),

        "total_ranking_checks":
            total_checks,

        "passed_ranking_checks":
            passed_checks,

        "total_edge_case_tests":
            len(edge_results),

        "passed_edge_case_tests":
            edge_passed,

        "failed_edge_case_tests":
            len(edge_results) - edge_passed,

        "default_scoring_status_distribution":
            dict(scoring_statuses),

        "default_requests_with_top_candidate":
            len(top_scores),

        "default_requests_without_top_candidate":
            len(extraction_results) - len(top_scores),

        "average_default_top_score":
            round(sum(top_scores) / len(top_scores), 6)
            if top_scores else None,

        "average_scoring_time_ms":
            round(
                sum(scoring_times)
                / len(scoring_times) * 1000,
                6
            ),

        "maximum_scoring_time_ms":
            round(max(scoring_times) * 1000, 6),

        "configuration_summary":
            configuration_summary,

        "llm_calls": 0,

        "new_model_inference_calls": 0,

        "total_benchmark_time":
            round(time.perf_counter() - start, 6)
    }

    report = {

        "summary": summary,

        "weight_configurations":
            WEIGHT_CONFIGURATIONS,

        "edge_case_results":
            edge_results,

        "default_ranked_results":
            default_ranked_results,

        "results": results,

        "limitations": [

            "Scoring weights are heuristic and not learned.",

            "Visual importance may already incorporate "
            "tracking persistence.",

            "Normalized cosine similarity is not a "
            "calibrated probability.",

            "Missing-feature weight redistribution can "
            "increase scores despite incomplete evidence.",

            "Ranking stability does not establish "
            "subject selection accuracy.",

            "Blocked preconditions remain blocked "
            "regardless of ranking.",

            "Temporal and geometric feasibility "
            "remain unverified."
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

    print("SUBJECT SCORING BENCHMARK")

    print("=" * 60)

    print(json.dumps(summary, indent=4))

    print("\nReport saved:", OUTPUT_PATH)

if __name__ == "__main__":

    run_benchmark()