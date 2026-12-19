import json
import os
import time

from dataclasses import asdict

from .ollama_provider import OllamaProvider
from .intent_parser import IntentParser


OUTPUT_PATH = "output/intent_test.json"


# --------------------------------
# 1. Test cases
# --------------------------------

TEST_CASES = [

    {
        "id": 1,
        "instruction":
            "Focus on the main person.",
        "expected": {
            "target_category": "person",
            "subject_mode": "single",
            "subject_count": 1,
            "semantic_query": "a person",
            "aspect_ratio": "9:16"
        }
    },

    {
        "id": 2,
        "instruction":
            "Keep both people visible.",
        "expected": {
            "target_category": "person",
            "subject_mode": "multiple",
            "subject_count": 2
        }
    },

    {
        "id": 3,
        "instruction":
            "Focus on the person holding "
            "a mobile phone.",
        "expected": {
        "target_category": "person",
        "subject_mode": "specific",
        "subject_count": 1,
        "semantic_query":
            "a person holding a mobile phone"
}
    },

    {
        "id": 4,
        "instruction":
            "Track the person sitting on a bench "
            "with smooth camera movement.",
        "expected": {
    "target_category": "person",
    "subject_mode": "specific",
    "subject_count": 1,
    "semantic_query":
        "a person sitting on a bench",
    "camera_preference": "smooth"
}
    },

    {
        "id": 5,
        "instruction":
            "Keep the camera static and "
            "blur the background.",
        "expected": {
    "subject_mode": "auto",
    "camera_preference": "static",
    "background_effect": "blur"
}
    },

    {
        "id": 6,
        "instruction":
            "Create a square video using "
            "a split-screen layout.",
        "expected": {
    "subject_mode": "auto",
    "aspect_ratio": "1:1",
    "layout_preference": "split_screen"
}
    },

    {
        "id": 7,
        "instruction":
            "Focus on the person wearing "
            "a red shirt.",
"expected": {
    "target_category": "person",
    "subject_mode": "specific",
    "subject_count": 1
}
    },

    {
        "id": 8,
        "instruction":
            "Keep the entire scene visible "
            "and preserve the surroundings.",
        "expected": {
    "subject_mode": "all",
    "preserve_context": True
}
    }

]


# --------------------------------
# 2. Compare extracted fields
# --------------------------------

def evaluate_intent(intent, expected):

    extracted = asdict(intent)

    checks = []

    for field, expected_value in expected.items():

        actual_value = extracted.get(field)

        checks.append({

            "field": field,

            "expected": expected_value,

            "actual": actual_value,

            "passed": (
                actual_value == expected_value
            )

        })

    return checks


# --------------------------------
# 3. Execute benchmark
# --------------------------------

def run_tests():

    provider = OllamaProvider()

    if not provider.health_check():

        raise RuntimeError(
            "Ollama server unavailable"
        )

    parser = IntentParser(provider)

    results = []

    successful_parses = 0
    passed_tests = 0

    total_fields = 0
    correct_fields = 0

    total_prompt_tokens = 0
    total_completion_tokens = 0

    total_generation_time = 0
    successful_latency = 0

    start_time = time.perf_counter()

    for test in TEST_CASES:

        print("\n" + "=" * 50)

        print("TEST:", test["id"])

        print(
            "Instruction:",
            test["instruction"]
        )

        total_fields += len(
            test["expected"]
        )

        try:

            intent, response = parser.parse(
                test["instruction"]
            )

            successful_parses += 1

            checks = evaluate_intent(
                intent,
                test["expected"]
            )

            passed_fields = sum(
                check["passed"]
                for check in checks
            )

            correct_fields += passed_fields

            passed = all(
                check["passed"]
                for check in checks
            )

            if passed:

                passed_tests += 1

            total_prompt_tokens += (
                response.prompt_tokens
            )

            total_completion_tokens += (
                response.completion_tokens
            )

            total_generation_time += (
                response.generation_time
            )

            successful_latency += (
                response.processing_time
            )

            result = {

                "test_id": test["id"],

                "instruction":
                    test["instruction"],

                "intent": asdict(intent),

                "validation": "passed",

                "field_checks": checks,

                "test_passed": passed,

                "processing_time":
                    response.processing_time,

                "prompt_tokens":
                    response.prompt_tokens,

                "completion_tokens":
                    response.completion_tokens,

                "generation_time":
                    response.generation_time,

                "tokens_per_second":
                    response.tokens_per_second

            }

            print(
                json.dumps(
                    asdict(intent),
                    indent=4
                )
            )

            print(
                "Field checks:",
                f"{passed_fields}/{len(checks)}"
            )

            print(
                "Result:",
                "PASSED" if passed else "FAILED"
            )

            print(
                "Latency:",
                response.processing_time,
                "sec"
            )

        except Exception as error:

            result = {

                "test_id": test["id"],

                "instruction":
                    test["instruction"],

                "validation": "failed",

                "test_passed": False,

                "error": str(error)

            }

            print("ERROR:", error)

        results.append(result)

    elapsed_time = (
        time.perf_counter() - start_time
    )

    total_tests = len(TEST_CASES)

    summary = {

        "model": provider.model,

        "total_tests": total_tests,

        "successful_parses":
            successful_parses,

        "parse_success_percent": round(
            successful_parses / total_tests * 100,
            4
        ),

        "passed_tests": passed_tests,

        "failed_tests":
            total_tests - passed_tests,

        "test_pass_percent": round(
            passed_tests / total_tests * 100,
            4
        ),

        "total_evaluated_fields":
            total_fields,

        "correct_fields":
            correct_fields,

        "field_accuracy_percent": round(
            correct_fields / total_fields * 100,
            4
        ),

        "total_prompt_tokens":
            total_prompt_tokens,

        "total_completion_tokens":
            total_completion_tokens,

        "average_successful_latency": round(
            successful_latency / successful_parses,
            4
        ) if successful_parses else None,

        "generation_throughput": round(
            total_completion_tokens /
            total_generation_time,
            4
        ) if total_generation_time else None,

        "total_processing_time": round(
            elapsed_time,
            4
        )

    }

    report = {

        "summary": summary,

        "results": results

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

    print("\n" + "=" * 50)

    print("INTENT BENCHMARK SUMMARY")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print(
        "\nReport saved:",
        OUTPUT_PATH
    )


if __name__ == "__main__":

    run_tests()