
import os
import json
import time

from collections import Counter

from .intent_schema import UserIntent

from .context_builder import ContextBuilder

from .ollama_provider import OllamaProvider

from .scene_planner import ScenePlanner


OUTPUT_PATH = "output/scene_planner_test.json"


# -----------------------------------------
# 1. Intent construction helper
# -----------------------------------------

def make_intent(
    instruction,
    category,
    mode,
    count=None,
    query=None,
    **kwargs
):

    return UserIntent(

        original_instruction=instruction,

        target_description=instruction,

        target_category=category,

        subject_mode=mode,

        subject_count=count,

        semantic_query=query,

        **kwargs
    )


# -----------------------------------------
# 2. Benchmark test cases
# -----------------------------------------

TEST_CASES = [

    {
        "scene_id": 5,

        "intent": make_intent(
            "Focus on a person.",
            "person", "single", 1,
            "a person"
        ),

        "expected": {
            "status": "planned",
            "selected_count": 1,
            "layout": "single_subject"
        }
    },

    {
        "scene_id": 5,

        "intent": make_intent(
            "Keep both people visible.",
            "person", "multiple", 2,
            "a person"
        ),

        "expected": {
            "status": "planned",
            "selected_count": 2,
            "camera_strategy": "group_tracking"
        }
    },

    {
        "scene_id": 2,

        "intent": make_intent(
            "Keep both people visible.",
            "person", "multiple", 2,
            "a person"
        ),

        "expected": {
            "status": "insufficient_evidence",
            "selected_count": 0
        }
    },

    {
        "scene_id": 5,

        "intent": make_intent(
            "Focus on a chair.",
            "chair", "single", 1,
            "a chair"
        ),

        "expected": {
            "status": "insufficient_evidence",
            "selected_count": 0
        }
    },

    {
        "scene_id": 3,

        "intent": make_intent(
            "Focus on a chair.",
            "chair", "single", 1,
            "a chair"
        ),

        "expected": {
            "status": "target_not_found",
            "selected_count": 0
        }
    },

    {
        "scene_id": 5,

        "intent": make_intent(
            "Focus on a bench.",
            "bench", "single", 1,
            "a bench"
        ),

        "expected": {
            "status": "planned",
            "selected_objects": ["S5_ID3"]
        }
    },

    {
        "scene_id": 2,

        "intent": make_intent(
            "Focus on a bench.",
            "bench", "single", 1,
            "a bench"
        ),

        "expected": {
            "status": "target_not_found",
            "selected_count": 0
        }
    },

    {
        "scene_id": 5,

        "intent": make_intent(
            "Preserve the entire scene.",
            "any", "all",
            preserve_context=True
        ),

        "expected": {
            "status": "planned",
            "layout": "fit_with_blur",
            "camera_strategy": "static"
        }
    },

    {
        "scene_id": 5,

        "intent": make_intent(
            "Focus on the person wearing a red shirt.",
            "person", "specific", 1,
            "a person wearing a red shirt"
        ),

        "expected": {
            "status": "insufficient_evidence",
            "selected_count": 0
        }
    },

    {
        "scene_id": 5,

        "intent": make_intent(
            "Focus on a person with a static camera.",
            "person", "single", 1,
            "a person",
            camera_preference="static"
        ),

        "expected": {
            "status": "planned",
            "selected_count": 1,
            "camera_strategy": "static",
            "camera_motion": "static"
        }
    }
]


# -----------------------------------------
# 3. Evaluate expected planning behavior
# -----------------------------------------

def evaluate_plan(result, expected):

    checks = []

    plan = result["plan"]

    for field, expected_value in expected.items():

        actual_value = None

        if result["structurally_valid"]:

            if field == "selected_count":

                actual_value = len(
                    plan["selected_objects"]
                )

            else:

                actual_value = plan.get(field)

        passed = (

            result["structurally_valid"]

            and actual_value == expected_value
        )

        checks.append({

            "field": field,

            "expected": expected_value,

            "actual": actual_value,

            "passed": passed
        })

    return checks


# -----------------------------------------
# 4. Execute integration benchmark
# -----------------------------------------

def run_benchmark():

    provider = OllamaProvider()

    if not provider.health_check():

        raise RuntimeError(
            "Ollama health check failed."
        )

    builder = ContextBuilder()

    planner = ScenePlanner(
        provider,
        builder
    )

    results = []

    status_counts = Counter()

    error_counts = Counter()

    total_start = time.perf_counter()

    for index, test in enumerate(
        TEST_CASES, start=1
    ):

        print("\n" + "=" * 60)

        print(
            f"TEST {index}/{len(TEST_CASES)}"
        )

        print("Scene:", test["scene_id"])

        print(
            "Instruction:",
            test["intent"].original_instruction
        )

        result = planner.plan_scene(

            test["scene_id"],

            test["intent"]
        )

        checks = evaluate_plan(
            result,
            test["expected"]
        )

        result["test_id"] = index

        result["expected_checks"] = checks

        result["test_passed"] = (

            result["structurally_valid"]

            and all(
                check["passed"]
                for check in checks
            )
        )

        if result["structurally_valid"]:

            plan = result["plan"]

            status_counts[plan["status"]] += 1

            print("STRUCTURAL VALIDATION: PASSED")

            print(json.dumps(plan, indent=4))

        else:

            error_counts[
                result["error_stage"]
            ] += 1

            print("STRUCTURAL VALIDATION: FAILED")

            print("Error:", result["error"])

        for check in checks:

            label = (
                "PASS"
                if check["passed"]
                else "FAIL"
            )

            print(

                f"[{label}] {check['field']} | "

                f"Expected: {check['expected']} | "

                f"Actual: {check['actual']}"
            )

        print(

            "Total time:",

            round(
                result["timings"]["total_time"],
                4
            ),

            "seconds"
        )

        results.append(result)


    # -------------------------------------
    # 5. Aggregate benchmark metrics
    # -------------------------------------

    total_tests = len(results)

    valid_count = sum(

        result["structurally_valid"]

        for result in results
    )

    passed_count = sum(

        result["test_passed"]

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

    responses = [

        result["response"]

        for result in results

        if result["response"] is not None
    ]

    total_prompt_tokens = sum(

        response["prompt_tokens"]

        for response in responses
    )

    total_completion_tokens = sum(

        response["completion_tokens"]

        for response in responses
    )

    total_generation_time = sum(

        response["generation_time"]

        for response in responses
    )

    inference_times = [

        result["timings"]["inference_time"]

        for result in results

        if "inference_time" in result["timings"]
    ]

    summary = {

        "model": provider.model,

        "total_tests": total_tests,

        "received_llm_responses": len(responses),

        "structurally_valid_plans": valid_count,

        "structurally_invalid_or_failed":
            total_tests - valid_count,

        "structural_success_percent": round(
            valid_count / total_tests * 100, 4
        ),

        "passed_behavior_tests": passed_count,

        "failed_behavior_tests":
            total_tests - passed_count,

        "behavior_test_pass_percent": round(
            passed_count / total_tests * 100, 4
        ),

        "total_expected_checks": len(all_checks),

        "correct_expected_checks": correct_checks,

        "expected_field_accuracy_percent": round(
            correct_checks / len(all_checks) * 100,
            4
        ),

        "status_distribution": dict(status_counts),

        "error_distribution": dict(error_counts),

        "total_prompt_tokens": total_prompt_tokens,

        "total_completion_tokens":
            total_completion_tokens,

        "average_prompt_tokens": round(

            total_prompt_tokens / len(responses),

            4

        ) if responses else None,

        "maximum_prompt_tokens": max(

            (
                response["prompt_tokens"]

                for response in responses
            ),

            default=0
        ),

        "average_inference_latency": round(

            sum(inference_times) /
            len(inference_times),

            4

        ) if inference_times else None,

        "generation_throughput": round(

            total_completion_tokens /
            total_generation_time,

            4

        ) if total_generation_time > 0 else None,

        "total_benchmark_time": round(

            time.perf_counter() - total_start,

            4
        )
    }


    # -------------------------------------
    # 6. Save benchmark report
    # -------------------------------------

    report = {

        "summary": summary,

        "results": results
    }

    os.makedirs("output", exist_ok=True)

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

    print("SCENE PLANNER BENCHMARK SUMMARY")

    print(json.dumps(summary, indent=4))

    print("\nReport saved:", OUTPUT_PATH)


if __name__ == "__main__":

    run_benchmark()
