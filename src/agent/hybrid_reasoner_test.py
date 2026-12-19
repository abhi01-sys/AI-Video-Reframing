import json
import time
import argparse

from pathlib import Path
from copy import deepcopy
from collections import Counter

from .llm_provider import LLMResponse
from .ollama_provider import OllamaProvider
from .hybrid_reasoner import HybridReasoner

from .decision_router_test import (
    make_context,
    make_ranking,
    make_selection,
    make_semantic
)


OUTPUT_PATH = Path("output/hybrid_reasoner_test.json")


class FakeProvider:

    def __init__(
        self,
        response_text="",
        finish_reason="stop",
        raise_error=False
    ):

        self.response_text = response_text
        self.finish_reason = finish_reason
        self.raise_error = raise_error
        self.calls = 0

    def generate(
        self,
        prompt,
        system_prompt="",
        json_mode=False,
        json_schema=None
    ):

        self.calls += 1

        if self.raise_error:
            raise RuntimeError("Simulated provider failure.")

        return LLMResponse(
            text=self.response_text,
            model="fake-model",
            provider="fake-provider",
            processing_time=0.0,
            prompt_tokens=0,
            completion_tokens=0,
            generation_time=0.0,
            tokens_per_second=0.0,
            finish_reason=self.finish_reason
        )


def make_response(choice_id, reason="Evidence-based choice."):

    return json.dumps({
        "choice_id": choice_id,
        "reason": reason
    })


def run_offline_tests():

    results = []

    def test(
        name,
        scores,
        expected_status,
        expected_accepted,
        expected_calls,
        expected_objects=None,
        response_text="",
        context_options=None,
        group=None,
        semantic_id=None,
        finish_reason="stop",
        provider_error=False,
        expected_error_stage=None,
        reasoner_options=None
    ):

        context = make_context(
            scores,
            **(context_options or {})
        )

        ranking = make_ranking(context, scores)

        selection = (
            make_selection(context, group)
            if group is not None else None
        )

        semantic = (
            make_semantic(context, semantic_id)
            if semantic_id is not None else None
        )

        provider = FakeProvider(
            response_text=response_text,
            finish_reason=finish_reason,
            raise_error=provider_error
        )

        reasoner = HybridReasoner(
            provider,
            **(reasoner_options or {})
        )

        inputs = (
            context,
            ranking,
            selection,
            semantic
        )

        original = deepcopy(inputs)

        start = time.perf_counter()

        result = reasoner.reason(*inputs)

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        eligible_ids = {
            obj["object_id"]
            for obj in context["objects"]
        }

        checks = {
            "expected_status": (
                result["decision_status"] == expected_status
            ),
            "expected_acceptance": (
                result["accepted"] == expected_accepted
            ),
            "expected_objects": (
                result["selected_objects"]
                == (expected_objects or [])
            ),
            "expected_llm_calls": (
                result["llm_calls"] == expected_calls
            ),
            "provider_call_count_matches": (
                provider.calls == result["llm_calls"]
            ),
            "eligible_selection": (
                set(result["selected_objects"])
                .issubset(eligible_ids)
            ),
            "expected_error_stage": (
                result["error_stage"] == expected_error_stage
            ),
            "no_invalid_selection": (
                result["accepted"]
                or not result["selected_objects"]
            ),
            "attribute_not_verified": (
                result["attribute_verified"] is False
            ),
            "identity_not_verified": (
                result["physical_identity_verified"] is False
            ),
            "execution_pending": (
                result["execution_feasibility"] == "pending"
            ),
            "input_unchanged": inputs == original
        }

        passed = all(checks.values())

        results.append({
            "test_name": name,
            "passed": passed,
            "elapsed_ms": elapsed,
            "checks": checks,
            "result": result
        })

        print(
            f"[{'PASS' if passed else 'FAIL'}] {name}"
        )

    # Deterministic bypass tests.

    test(
        "single_candidate_bypass",
        [0.80],
        "selected", True, 0,
        ["S1_ID1"]
    )

    test(
        "clear_margin_bypass",
        [0.90, 0.60],
        "selected", True, 0,
        ["S1_ID1"]
    )

    test(
        "missing_target_bypass",
        [],
        "target_not_found", True, 0
    )

    test(
        "specific_attribute_bypass",
        [0.90],
        "insufficient_evidence", True, 0,
        context_options={"mode": "specific"}
    )

    test(
        "unsupported_request_bypass",
        [0.80],
        "unsupported", True, 0,
        context_options={
            "unsupported": ["unsupported effect"]
        }
    )

    test(
        "preserve_context_bypass",
        [],
        "preserve_context", True, 0,
        context_options={
            "mode": "all",
            "category": "any",
            "count": None,
            "preserve_context": True
        }
    )

    test(
        "valid_group_bypass",
        [0.80, 0.75],
        "selected", True, 0,
        ["S1_ID1", "S1_ID2"],
        context_options={
            "mode": "multiple",
            "count": 2
        },
        group=True
    )

    test(
        "invalid_group_bypass",
        [0.80, 0.75],
        "insufficient_evidence", True, 0,
        context_options={
            "mode": "multiple",
            "count": 2
        },
        group=False
    )

    # Valid LLM response tests.

    test(
        "valid_first_alternative",
        [0.80, 0.78],
        "selected", True, 1,
        ["S1_ID1"],
        response_text=make_response("A1")
    )

    test(
        "valid_second_alternative",
        [0.80, 0.78],
        "selected", True, 1,
        ["S1_ID2"],
        response_text=make_response("A2")
    )

    test(
        "valid_abstention",
        [0.80, 0.78],
        "insufficient_evidence", True, 1,
        response_text=make_response("ABSTAIN")
    )

    test(
        "semantic_conflict_resolution",
        [0.85, 0.60],
        "selected", True, 1,
        ["S1_ID2"],
        semantic_id="S1_ID2",
        response_text=make_response("A2")
    )

    # Invalid LLM response tests.

    invalid_cases = [
        (
            "unknown_alternative",
            make_response("A99"),
            "response_validation"
        ),
        (
            "hallucinated_object_id",
            make_response("S99_ID99"),
            "response_validation"
        ),
        (
            "excluded_weak_candidate",
            make_response("A3"),
            "response_validation"
        ),
        (
            "missing_reason",
            '{"choice_id":"A1"}',
            "response_validation"
        ),
        (
            "empty_reason",
            make_response("A1", ""),
            "response_validation"
        ),
        (
            "whitespace_reason",
            make_response("A1", "   "),
            "response_validation"
        ),
        (
            "extra_property",
            '{"choice_id":"A1","reason":"test","extra":true}',
            "response_validation"
        ),
        (
            "wrong_choice_type",
            '{"choice_id":1,"reason":"test"}',
            "response_validation"
        ),
        (
            "wrong_reason_type",
            '{"choice_id":"A1","reason":123}',
            "response_validation"
        ),
        (
            "reason_too_long",
            make_response("A1", "x" * 301),
            "response_validation"
        ),
        (
            "malformed_json",
            '{"choice_id":"A1"',
            "json_parsing"
        ),
        (
            "markdown_wrapped_json",
            '```json\n{"choice_id":"A1","reason":"test"}\n```',
            "json_parsing"
        ),
        (
            "duplicate_json_keys",
            '{"choice_id":"A1","choice_id":"A2","reason":"test"}',
            "json_parsing"
        ),
        (
            "invalid_json_constant",
            '{"choice_id":"A1","reason":NaN}',
            "json_parsing"
        ),
        (
            "json_array",
            '["A1","test"]',
            "response_validation"
        ),
        (
            "empty_response",
            "",
            "json_parsing"
        )
    ]

    for name, response, error_stage in invalid_cases:

        test(
            name,
            [0.80, 0.78, 0.20],
            "insufficient_evidence",
            False,
            1,
            response_text=response,
            expected_error_stage=error_stage
        )

    test(
        "truncated_response",
        [0.80, 0.78],
        "insufficient_evidence", False, 1,
        response_text=make_response("A1"),
        finish_reason="length",
        expected_error_stage="llm_inference"
    )

    test(
        "provider_failure",
        [0.80, 0.78],
        "insufficient_evidence", False, 1,
        provider_error=True,
        expected_error_stage="llm_inference"
    )

    test(
        "prompt_budget_exceeded",
        [0.80, 0.78],
        "insufficient_evidence", False, 0,
        reasoner_options={
            "context_window": 100,
            "output_token_budget": 20,
            "safety_reserve": 20
        },
        expected_error_stage="prompt_construction"
    )

    return results


def run_live_tests():

    provider = OllamaProvider(
        model="qwen2.5:3b",
        temperature=0.1,
        context_length=4096,
        max_tokens=512,
        timeout=180,
        seed=42
    )

    if not provider.health_check():
        raise RuntimeError("Ollama provider is unavailable.")

    reasoner = HybridReasoner(provider)

    test_cases = [
        {
            "name": "clear_candidate",
            "scores": [0.90, 0.60],
            "expected_calls": 0
        },
        {
            "name": "competitive_candidates",
            "scores": [0.80, 0.78],
            "expected_calls": 1
        },
        {
            "name": "identical_scores",
            "scores": [0.80, 0.80],
            "expected_calls": 1
        },
        {
            "name": "weak_candidate_exclusion",
            "scores": [0.80, 0.78, 0.20],
            "expected_calls": 1
        },
        {
            "name": "semantic_visual_conflict",
            "scores": [0.85, 0.60],
            "semantic_id": "S1_ID2",
            "expected_calls": 1
        },
        {
            "name": "missing_target",
            "scores": [],
            "expected_calls": 0
        }
    ]

    results = []

    for case in test_cases:

        context = make_context(case["scores"])

        ranking = make_ranking(
            context,
            case["scores"]
        )

        semantic = (
            make_semantic(context, case["semantic_id"])
            if "semantic_id" in case else None
        )

        start = time.perf_counter()

        result = reasoner.reason(
            context,
            ranking,
            semantic_result=semantic
        )

        elapsed = time.perf_counter() - start

        allowed_groups = {
            tuple(sorted(group))
            for group in result["alternative_mapping"].values()
        }

        selected = result["selected_objects"]

        if result["llm_required"]:

            selection_valid = (
                not selected
                or tuple(sorted(selected)) in allowed_groups
            )

        else:

            selection_valid = (
                selected
                == result["routing_decision"]["selected_objects"]
            )

        checks = {
            "expected_call_count": (
                result["llm_calls"] == case["expected_calls"]
            ),
            "accepted_decision": result["accepted"],
            "selection_valid": selection_valid,
            "safe_failure": (
                result["accepted"] or not selected
            ),
            "attribute_not_verified": (
                result["attribute_verified"] is False
            ),
            "identity_not_verified": (
                result["physical_identity_verified"] is False
            ),
            "execution_pending": (
                result["execution_feasibility"] == "pending"
            )
        }

        passed = all(checks.values())

        results.append({
            "test_name": case["name"],
            "passed": passed,
            "elapsed_seconds": elapsed,
            "checks": checks,
            "result": result
        })

        print(
            f"[{'PASS' if passed else 'FAIL'}] "
            f"{case['name']} | "
            f"{result['decision_status']} | "
            f"LLM calls: {result['llm_calls']} | "
            f"{elapsed:.3f}s"
        )

    return results


def summarize_offline(results):

    total = len(results)

    passed = sum(item["passed"] for item in results)

    checks = sum(
        len(item["checks"])
        for item in results
    )

    passed_checks = sum(
        sum(item["checks"].values())
        for item in results
    )

    return {
        "total_tests": total,
        "passed_tests": passed,
        "failed_tests": total - passed,
        "pass_percent": passed / total * 100,
        "total_individual_checks": checks,
        "passed_individual_checks": passed_checks,
        "simulated_provider_calls": sum(
            item["result"]["llm_calls"]
            for item in results
        ),
        "actual_llm_calls": 0,
        "accepted_decisions": sum(
            item["result"]["accepted"]
            for item in results
        ),
        "safe_rejections": sum(
            not item["result"]["accepted"]
            and not item["result"]["selected_objects"]
            for item in results
        ),
        "decision_status_distribution": dict(Counter(
            item["result"]["decision_status"]
            for item in results
        )),
        "average_test_time_ms": sum(
            item["elapsed_ms"] for item in results
        ) / total
    }


def summarize_live(results):

    total = len(results)

    passed = sum(item["passed"] for item in results)

    llm_results = [
        item["result"]
        for item in results
        if item["result"]["llm_calls"] > 0
    ]

    responses = [
        result["llm_response"]
        for result in llm_results
        if result["llm_response"] is not None
    ]

    llm_calls = sum(
        result["llm_calls"]
        for result in llm_results
    )

    inference_times = [
        result["timings"].get("inference_time", 0)
        for result in llm_results
    ]

    accepted_llm = sum(
        result["accepted"]
        for result in llm_results
    )

    valid_responses = sum(
        result["response_validation"] is not None
        and result["response_validation"]["valid"]
        for result in llm_results
    )

    return {
        "total_tests": total,
        "passed_tests": passed,
        "failed_tests": total - passed,
        "pass_percent": passed / total * 100,
        "llm_call_attempts": llm_calls,
        "completed_llm_responses": len(responses),
        "deterministic_bypass_count": total - len(llm_results),
        "call_attempt_reduction_percent": (
            (total - llm_calls) / total * 100
        ),
        "valid_llm_responses": valid_responses,
        "accepted_llm_decisions": accepted_llm,
        "llm_acceptance_percent": (
            accepted_llm / len(llm_results) * 100
            if llm_results else None
        ),
        "llm_selected_count": sum(
            result["accepted"]
            and result["decision_status"] == "selected"
            for result in llm_results
        ),
        "llm_abstention_count": sum(
            result["accepted"]
            and result["choice_id"] == "ABSTAIN"
            for result in llm_results
        ),
        "invalid_llm_decisions": sum(
            not result["accepted"]
            for result in llm_results
        ),
        "total_prompt_tokens": sum(
            response["prompt_tokens"]
            for response in responses
        ),
        "total_completion_tokens": sum(
            response["completion_tokens"]
            for response in responses
        ),
        "average_inference_seconds": (
            sum(inference_times) / len(inference_times)
            if inference_times else None
        ),
        "average_generation_tokens_per_second": (
            sum(
                response["tokens_per_second"]
                for response in responses
            ) / len(responses)
            if responses else None
        ),
        "total_test_time_seconds": sum(
            item["elapsed_seconds"]
            for item in results
        )
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--live",
        action="store_true",
        help="Run additional live Ollama tests."
    )

    args = parser.parse_args()

    start = time.perf_counter()

    print("\nOFFLINE HYBRID REASONING TESTS\n")

    offline_results = run_offline_tests()

    offline_summary = summarize_offline(offline_results)

    report = {
        "offline_summary": offline_summary,
        "offline_results": offline_results,
        "live_summary": None,
        "live_results": [],
        "live_error": None,
        "limitations": [
            "Offline provider responses are simulated.",
            "Live tests use synthetic candidate evidence.",
            "Accepted alternatives are not ground-truth labels.",
            "Generated explanations are not fact-checked.",
            "Call reduction assumes one call per request.",
            "Group-level LLM routing remains unimplemented.",
            "Physical identity remains unverified.",
            "Geometric feasibility remains unverified."
        ]
    }

    if args.live and offline_summary["failed_tests"] == 0:

        print("\nLIVE OLLAMA REASONING TESTS\n")

        try:

            live_results = run_live_tests()

            report["live_results"] = live_results

            report["live_summary"] = summarize_live(
                live_results
            )

        except Exception as error:

            report["live_error"] = str(error)

            print(f"Live benchmark error: {error}")

    report["total_benchmark_time_seconds"] = (
        time.perf_counter() - start
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 60)
    print("HYBRID REASONING BENCHMARK")
    print("=" * 60)

    print(json.dumps({
        "offline_summary": report["offline_summary"],
        "live_summary": report["live_summary"],
        "live_error": report["live_error"],
        "total_benchmark_time_seconds": (
            report["total_benchmark_time_seconds"]
        )
    }, indent=4))

    print(f"\nReport saved: {OUTPUT_PATH}")

    failed = (
        offline_summary["failed_tests"] > 0
        or report["live_error"] is not None
        or (
            report["live_summary"] is not None
            and report["live_summary"]["failed_tests"] > 0
        )
    )

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()