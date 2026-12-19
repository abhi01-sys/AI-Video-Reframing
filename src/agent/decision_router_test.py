import json
import time

from pathlib import Path
from copy import deepcopy
from collections import Counter

from .decision_router import DecisionRouter


OUTPUT_PATH = Path("output/decision_router_test.json")


def make_context(
    scores,
    mode="single",
    category="person",
    count=1,
    preserve_context=False,
    omitted=0,
    unsupported=None
):

    objects = []

    for index, score in enumerate(scores, start=1):

        objects.append({
            "object_id": f"S1_ID{index}",
            "label": category,
            "category_match": True,
            "retained_by_importance_filter": True
        })

    return {
        "scene_id": 1,
        "intent": {
            "original_instruction": "Synthetic routing test.",
            "target_category": category,
            "subject_mode": mode,
            "subject_count": count,
            "preserve_context": preserve_context,
            "unsupported_requests": unsupported or []
        },
        "objects": objects,
        "attribute_verified": False,
        "omitted_object_count": omitted,
        "target_evidence_status": (
            "candidate_available"
            if objects
            else "no_matching_evidence"
        )
    }


def make_ranking(context, scores):

    return {
        "scene_id": context["scene_id"],
        "instruction": context["intent"]["original_instruction"],
        "ranked_candidates": [
            {
                "object_id": obj["object_id"],
                "subject_score": score
            }
            for obj, score in zip(
                context["objects"], scores
            )
        ]
    }


def make_selection(context, selected=True):

    return {
        "scene_id": context["scene_id"],
        "instruction": context["intent"]["original_instruction"],
        "selection_status": (
            "selected"
            if selected
            else "insufficient_evidence"
        ),
        "required_subject_count": 2,
        "selected_objects": (
            ["S1_ID1", "S1_ID2"]
            if selected
            else []
        ),
        "valid_combination_count": (
            1 if selected else 0
        )
    }


def make_semantic(context, object_id):

    return {
        "scene_id": context["scene_id"],
        "instruction": context["intent"]["original_instruction"],
        "matching_status": "supported_match",
        "recommended_object_id": object_id
    }


def run_tests():

    router = DecisionRouter()

    results = []

    def test(
        name,
        scores,
        expected_route,
        expected_status,
        expected_objects=None,
        context_options=None,
        group=None,
        semantic_id=None,
        expected_alternatives=None
    ):

        context = make_context(
            scores,
            **(context_options or {})
        )

        ranking = make_ranking(context, scores)

        selection = (
            make_selection(context, group)
            if group is not None
            else None
        )

        semantic = (
            make_semantic(context, semantic_id)
            if semantic_id is not None
            else None
        )

        inputs = (
            context,
            ranking,
            selection,
            semantic
        )

        original = deepcopy(inputs)

        start = time.perf_counter()

        decision = router.route(*inputs)

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        eligible = {
            obj["object_id"]
            for obj in context["objects"]
        }

        checks = {
            "expected_route": (
                decision["route"] == expected_route
            ),
            "expected_status": (
                decision["decision_status"]
                == expected_status
            ),
            "expected_selection": (
                decision["selected_objects"]
                == (expected_objects or [])
            ),
            "eligible_selection": (
                set(decision["selected_objects"])
                .issubset(eligible)
            ),
            "eligible_alternatives": all(
                set(group).issubset(eligible)
                for group in decision["allowed_alternatives"]
            ),
            "llm_flag_consistent": (
                decision["llm_required"]
                == (expected_route == "llm")
            ),
            "attribute_not_verified": (
                decision["attribute_verified"] is False
            ),
            "identity_not_verified": (
                decision["physical_identity_verified"] is False
            ),
            "execution_pending": (
                decision["execution_feasibility"]
                == "pending"
            ),
            "input_unchanged": inputs == original,
            "deterministic_output": (
                router.route(*inputs) == decision
            )
        }

        if expected_alternatives is not None:

            checks["expected_alternatives"] = (
                decision["allowed_alternatives"]
                == expected_alternatives
            )

        passed = all(checks.values())

        results.append({
            "test_name": name,
            "passed": passed,
            "routing_time_ms": elapsed,
            "checks": checks,
            "decision": decision
        })

        print(
            f"[{'PASS' if passed else 'FAIL'}] {name}"
        )

    test(
        "single_candidate",
        [0.80],
        "deterministic",
        "selected",
        ["S1_ID1"]
    )

    test(
        "clear_score_margin",
        [0.85, 0.60],
        "deterministic",
        "selected",
        ["S1_ID1"]
    )

    test(
        "competitive_candidates",
        [0.80, 0.78],
        "llm",
        "pending_llm",
        expected_alternatives=[
            ["S1_ID1"], ["S1_ID2"]
        ]
    )

    test(
        "identical_scores",
        [0.80, 0.80],
        "llm",
        "pending_llm",
        expected_alternatives=[
            ["S1_ID1"], ["S1_ID2"]
        ]
    )

    test(
        "weak_candidate_excluded_from_llm",
        [0.80, 0.78, 0.20],
        "llm",
        "pending_llm",
        expected_alternatives=[
            ["S1_ID1"], ["S1_ID2"]
        ]
    )

    test(
        "target_not_found",
        [],
        "deterministic",
        "target_not_found"
    )

    test(
        "unsupported_request",
        [0.80],
        "deterministic",
        "unsupported",
        context_options={
            "unsupported": ["unsupported effect"]
        }
    )

    test(
        "specific_attribute_unverified",
        [0.90],
        "deterministic",
        "insufficient_evidence",
        context_options={
            "mode": "specific"
        }
    )

    test(
        "entire_scene",
        [],
        "deterministic",
        "preserve_context",
        context_options={
            "mode": "all",
            "category": "any",
            "count": None,
            "preserve_context": True
        }
    )

    test(
        "insufficient_subject_count",
        [0.80],
        "deterministic",
        "insufficient_evidence",
        context_options={
            "mode": "multiple",
            "count": 2
        }
    )

    test(
        "valid_multi_subject_group",
        [0.80, 0.75],
        "deterministic",
        "selected",
        ["S1_ID1", "S1_ID2"],
        context_options={
            "mode": "multiple",
            "count": 2
        },
        group=True
    )

    test(
        "invalid_multi_subject_group",
        [0.80, 0.75],
        "deterministic",
        "insufficient_evidence",
        context_options={
            "mode": "multiple",
            "count": 2
        },
        group=False
    )

    test(
        "missing_group_evidence",
        [0.80, 0.75],
        "deterministic",
        "insufficient_evidence",
        context_options={
            "mode": "multiple",
            "count": 2
        }
    )

    test(
        "unscorable_candidate",
        [0.80, None],
        "deterministic",
        "insufficient_evidence"
    )

    test(
        "omitted_candidate_evidence",
        [0.80],
        "deterministic",
        "insufficient_evidence",
        context_options={
            "omitted": 1
        }
    )

    test(
        "semantic_visual_agreement",
        [0.85, 0.60],
        "deterministic",
        "selected",
        ["S1_ID1"],
        semantic_id="S1_ID1"
    )

    test(
        "semantic_visual_conflict",
        [0.85, 0.60],
        "llm",
        "pending_llm",
        semantic_id="S1_ID2",
        expected_alternatives=[
            ["S1_ID1"], ["S1_ID2"]
        ]
    )

    test(
        "all_subjects_deferred",
        [0.80, 0.75],
        "deterministic",
        "deferred",
        context_options={
            "mode": "all",
            "count": None
        }
    )

    return results


def run_edge_cases():

    router = DecisionRouter()

    results = []

    def expect_error(name, function):

        try:
            function()
            passed = False

        except ValueError:
            passed = True

        results.append({
            "test_name": name,
            "passed": passed
        })

        print(
            f"[{'PASS' if passed else 'FAIL'}] {name}"
        )

    for name, score in [
        ("negative_score", -0.1),
        ("score_above_one", 1.1),
        ("nan_score", float("nan")),
        ("infinite_score", float("inf")),
        ("boolean_score", True)
    ]:

        context = make_context([score])
        ranking = make_ranking(context, [score])

        expect_error(
            name,
            lambda: router.route(context, ranking)
        )

    context = make_context([0.8])
    ranking = make_ranking(context, [0.8])

    wrong_scene = deepcopy(ranking)
    wrong_scene["scene_id"] = 2

    expect_error(
        "wrong_scene_evidence",
        lambda: router.route(context, wrong_scene)
    )

    wrong_instruction = deepcopy(ranking)
    wrong_instruction["instruction"] = "Another instruction."

    expect_error(
        "wrong_instruction_evidence",
        lambda: router.route(context, wrong_instruction)
    )

    duplicate = deepcopy(ranking)

    duplicate["ranked_candidates"].append(
        deepcopy(duplicate["ranked_candidates"][0])
    )

    expect_error(
        "duplicate_ranked_candidate",
        lambda: router.route(context, duplicate)
    )

    expect_error(
        "ineligible_semantic_recommendation",
        lambda: router.route(
            context,
            ranking,
            semantic_result=make_semantic(
                context, "UNKNOWN_ID"
            )
        )
    )

    expect_error(
        "invalid_margin",
        lambda: DecisionRouter(-0.1)
    )

    return results


def main():

    start = time.perf_counter()

    results = run_tests()
    edge_cases = run_edge_cases()

    total = len(results)

    passed = sum(
        result["passed"]
        for result in results
    )

    route_counts = Counter(
        result["decision"]["route"]
        for result in results
    )

    status_counts = Counter(
        result["decision"]["decision_status"]
        for result in results
    )

    total_checks = sum(
        len(result["checks"])
        for result in results
    )

    passed_checks = sum(
        sum(result["checks"].values())
        for result in results
    )

    edge_passed = sum(
        result["passed"]
        for result in edge_cases
    )

    summary = {
        "total_routing_tests": total,
        "passed_routing_tests": passed,
        "failed_routing_tests": total - passed,
        "test_pass_percent": passed / total * 100,
        "total_individual_checks": total_checks,
        "passed_individual_checks": passed_checks,
        "total_edge_case_tests": len(edge_cases),
        "passed_edge_case_tests": edge_passed,
        "failed_edge_case_tests": (
            len(edge_cases) - edge_passed
        ),
        "route_distribution": dict(route_counts),
        "decision_status_distribution": dict(status_counts),
        "requests_requiring_llm": route_counts["llm"],
        "requests_not_requiring_llm": (
            route_counts["deterministic"]
        ),
        "potential_llm_call_reduction_percent": (
            route_counts["deterministic"] / total * 100
        ),
        "average_routing_time_ms": sum(
            result["routing_time_ms"]
            for result in results
        ) / total,
        "maximum_routing_time_ms": max(
            result["routing_time_ms"]
            for result in results
        ),
        "actual_llm_calls": 0,
        "new_model_inference_calls": 0,
        "total_benchmark_time": (
            time.perf_counter() - start
        )
    }

    report = {
        "summary": summary,
        "results": results,
        "edge_case_results": edge_cases,
        "limitations": [
            "Synthetic routing tests only.",
            "Score margin is a heuristic.",
            "No live LLM inference performed.",
            "Potential call reduction assumes one call per request.",
            "Group-level LLM alternatives are not implemented yet.",
            "Physical identity and execution feasibility remain unverified."
        ]
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_PATH.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 60)
    print("DECISION ROUTER BENCHMARK")
    print("=" * 60)

    print(json.dumps(summary, indent=4))

    print(f"\nReport saved: {OUTPUT_PATH}")

    if passed != total or edge_passed != len(edge_cases):
        raise SystemExit(1)


if __name__ == "__main__":
    main()