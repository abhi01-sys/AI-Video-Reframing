
import os
import json
import time

from collections import Counter

from .context_builder import ContextBuilder

from .ollama_provider import OllamaProvider

from .scene_planner import ScenePlanner

from .validated_planner import ValidatedPlanner

from .semantic_validator import (
    validate_semantic_plan
)

from .scene_planner_test import (
    TEST_CASES,
    evaluate_plan
)


BASELINE_PATH = (
    "output/scene_planner_baseline.json"
)

OUTPUT_PATH = (
    "output/semantic_validation_test.json"
)


# -----------------------------------------
# 1. Offline baseline replay
# -----------------------------------------

def replay_baseline():

    with open(
        BASELINE_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        baseline = json.load(file)

    results = []

    rule_counts = Counter()

    start = time.perf_counter()

    print("\n" + "=" * 60)

    print("OFFLINE BASELINE REPLAY")

    for old_result in baseline["results"]:

        validation = validate_semantic_plan(

            old_result["plan"],

            old_result["context"]
        )

        for error in validation["errors"]:

            rule_counts[error["rule"]] += 1

        results.append({

            "test_id": old_result["test_id"],

            "scene_id": old_result["scene_id"],

            "instruction":
                old_result["instruction"],

            "validation": validation
        })

        print(

            f"Test {old_result['test_id']} | "

            f"Accepted: {validation['valid']} | "

            f"Errors: {validation['error_count']}"
        )

    accepted = sum(

        item["validation"]["valid"]

        for item in results
    )

    summary = {

        "total_replayed": len(results),

        "accepted": accepted,

        "rejected": len(results) - accepted,

        "llm_calls": 0,

        "violation_distribution":
            dict(rule_counts),

        "processing_time":
            time.perf_counter() - start
    }

    return {

        "summary": summary,

        "results": results
    }


# -----------------------------------------
# 2. Live validated planning benchmark
# -----------------------------------------

def run_live_benchmark():

    provider = OllamaProvider()

    if not provider.health_check():

        raise RuntimeError(
            "Ollama health check failed."
        )

    builder = ContextBuilder()

    base_planner = ScenePlanner(
        provider,
        builder
    )

    planner = ValidatedPlanner(
        base_planner
    )

    results = []

    rule_counts = Counter()

    start = time.perf_counter()

    for index, test in enumerate(
        TEST_CASES,
        start=1
    ):

        print("\n" + "=" * 60)

        print(f"TEST {index}/{len(TEST_CASES)}")

        print("Scene:", test["scene_id"])

        print(
            "Instruction:",
            test["intent"].original_instruction
        )

        result = planner.plan_scene(

            test["scene_id"],

            test["intent"]
        )

        # Preserve original expected-field
        # checks for baseline comparison.

        checks = evaluate_plan(
            result,
            test["expected"]
        )

        result["test_id"] = index

        result["expected_checks"] = checks

        result["original_behavior_passed"] = (

            result["structurally_valid"]

            and all(
                check["passed"]
                for check in checks
            )
        )

        # Stronger acceptance requirement

        result["validated_behavior_passed"] = (

            result["accepted"]

            and result["original_behavior_passed"]
        )

        for error in result[
            "semantic_validation"
        ]["errors"]:

            rule_counts[error["rule"]] += 1

        print(

            "Decision source:",

            result["decision_source"]
        )

        print(

            "Structural validation:",

            result["structurally_valid"]
        )

        print(

            "Semantic validation:",

            result["semantically_valid"]
        )

        print("Accepted:", result["accepted"])

        if result["plan"] is not None:

            print(json.dumps(
                result["plan"],
                indent=4
            ))

        for error in result[
            "semantic_validation"
        ]["errors"]:

            print(

                f"[VIOLATION] {error['rule']}: "

                f"{error['message']}"
            )

        print(

            "Time:",

            round(
                result["timings"][
                    "validated_total_time"
                ],
                4
            ),

            "seconds"
        )

        results.append(result)


    # -------------------------------------
    # 3. Aggregate metrics
    # -------------------------------------

    total = len(results)

    llm_results = [

        result

        for result in results

        if result["llm_called"]
    ]

    deterministic_results = [

        result

        for result in results

        if not result["llm_called"]
    ]

    structural_count = sum(

        result["structurally_valid"]

        for result in results
    )

    accepted_count = sum(

        result["accepted"]

        for result in results
    )

    original_passed = sum(

        result["original_behavior_passed"]

        for result in results
    )

    validated_passed = sum(

        result["validated_behavior_passed"]

        for result in results
    )

    all_checks = [

        check

        for result in results

        for check in result["expected_checks"]
    ]

    correct_checks = sum(

        check["passed"]

        for check in all_checks
    )

    accepted_llm = sum(

        result["accepted"]

        for result in llm_results
    )

    accepted_deterministic = sum(

        result["accepted"]

        for result in deterministic_results
    )

    responses = [

        result["response"]

        for result in llm_results

        if result["response"] is not None
    ]

    summary = {

        "total_tests": total,

        "llm_planning_paths":
            len(llm_results),

        "received_llm_responses":
            len(responses),

        "deterministic_responses":
            len(deterministic_results),

        "avoided_llm_call_percent": round(

            len(deterministic_results)
            / total * 100,

            4
        ),

        "structurally_valid":
            structural_count,

        "structural_success_percent": round(

            structural_count / total * 100,

            4
        ),

        "semantically_accepted":
            accepted_count,

        "semantically_rejected":
            total - accepted_count,

        "semantic_acceptance_percent": round(

            accepted_count / total * 100,

            4
        ),

        "accepted_llm_plans":
            accepted_llm,

        "rejected_llm_plans":
            len(llm_results) - accepted_llm,

        "accepted_deterministic_responses":
            accepted_deterministic,

        "original_behavior_tests_passed":
            original_passed,

        "original_behavior_pass_percent": round(

            original_passed / total * 100,

            4
        ),

        "validated_behavior_tests_passed":
            validated_passed,

        "validated_behavior_pass_percent": round(

            validated_passed / total * 100,

            4
        ),

        "total_expected_checks":
            len(all_checks),

        "correct_expected_checks":
            correct_checks,

        "expected_field_accuracy_percent": round(

            correct_checks / len(all_checks) * 100,

            4
        ),

        "total_prompt_tokens": sum(

            response["prompt_tokens"]

            for response in responses
        ),

        "total_completion_tokens": sum(

            response["completion_tokens"]

            for response in responses
        ),

        "average_precondition_ms": round(

            sum(

                result["timings"][
                    "precondition_time"
                ]

                for result in results

            ) / total * 1000,

            6
        ),

        "average_semantic_validation_ms": round(

            sum(

                result["timings"][
                    "semantic_validation_time"
                ]

                for result in results

            ) / total * 1000,

            6
        ),

        "violation_distribution":
            dict(rule_counts),

        "total_benchmark_time": round(

            time.perf_counter() - start,

            4
        )
    }

    return {

        "summary": summary,

        "results": results
    }


# -----------------------------------------
# 4. Save combined benchmark
# -----------------------------------------

def main():

    replay = replay_baseline()

    print("\nOFFLINE REPLAY SUMMARY")

    print(json.dumps(
        replay["summary"],
        indent=4
    ))

    live = run_live_benchmark()

    report = {

        "offline_replay": replay,

        "live_benchmark": live
    }

    os.makedirs(
        "output",
        exist_ok=True
    )

    with open(

        OUTPUT_PATH,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            report,

            file,

            indent=4,

            ensure_ascii=False
        )

    print("\n" + "=" * 60)

    print("SEMANTIC VALIDATION BENCHMARK")

    print(json.dumps(
        live["summary"],
        indent=4
    ))

    print("\nReport saved:", OUTPUT_PATH)


if __name__ == "__main__":

    main()
