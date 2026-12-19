
import json
import os
import time

from copy import deepcopy

from .context_builder import ContextBuilder
from .intent_schema import UserIntent
from .plan_schema import PLAN_SCHEMA

from .dynamic_schema import (
    build_dynamic_schema,
    get_eligible_object_ids,
    validate_dynamic_plan
)


OUTPUT_PATH = "output/dynamic_schema_test.json"


# -----------------------------------------
# 1. Create test intents
# -----------------------------------------

TEST_INTENTS = [

    UserIntent(
        original_instruction="Focus on a person.",
        target_description="person",
        target_category="person",
        subject_mode="single",
        subject_count=1,
        semantic_query="a person"
    ),

    UserIntent(
        original_instruction="Keep both people visible.",
        target_description="both people",
        target_category="person",
        subject_mode="multiple",
        subject_count=2,
        semantic_query="a person"
    ),

    UserIntent(
        original_instruction="Focus on a chair.",
        target_description="chair",
        target_category="chair",
        subject_mode="single",
        subject_count=1,
        semantic_query="a chair"
    ),

    UserIntent(
        original_instruction="Focus on a bench.",
        target_description="bench",
        target_category="bench",
        subject_mode="single",
        subject_count=1,
        semantic_query="a bench"
    ),

    UserIntent(
        original_instruction="Preserve the entire scene.",
        target_description="entire scene",
        target_category="any",
        subject_mode="all",
        preserve_context=True
    )

]


# -----------------------------------------
# 2. Construct structural test plan
# -----------------------------------------

def create_test_plan(context):

    eligible_ids = get_eligible_object_ids(
        context
    )

    return {

        "scene_id": context["scene_id"],

        "status": "insufficient_evidence",

        "selected_objects": eligible_ids[:1],

        "layout": "none",

        "camera_strategy": "none",

        "camera_motion": "none",

        "background_effect": "none",

        "aspect_ratio": context[
            "intent"
        ]["aspect_ratio"],

        "reason": "Dynamic schema test fixture.",

        "warnings": []

    }


# -----------------------------------------
# 3. Generate validation test cases
# -----------------------------------------

def create_validation_cases(context):

    base = create_test_plan(context)

    cases = []

    def add_case(name, plan, expected_valid):

        cases.append({
            "name": name,
            "plan": plan,
            "expected_valid": expected_valid
        })

    # Case 1: Valid structural fixture

    add_case(
        "valid_structure",
        deepcopy(base),
        True
    )

    # Case 2: Incorrect scene ID

    plan = deepcopy(base)
    plan["scene_id"] += 100

    add_case("wrong_scene_id", plan, False)

    # Case 3: String scene ID

    plan = deepcopy(base)
    plan["scene_id"] = str(plan["scene_id"])

    add_case("string_scene_id", plan, False)

    # Case 4: Floating-point scene ID

    plan = deepcopy(base)
    plan["scene_id"] = float(plan["scene_id"])

    add_case("float_scene_id", plan, False)

    # Case 5: Hallucinated object

    plan = deepcopy(base)
    plan["selected_objects"] = ["UNKNOWN_ID"]

    add_case("unknown_object", plan, False)

    # Case 6: Duplicate object IDs

    plan = deepcopy(base)

    eligible_ids = get_eligible_object_ids(
        context
    )

    object_id = (
        eligible_ids[0]
        if eligible_ids
        else "UNKNOWN_ID"
    )

    plan["selected_objects"] = [
        object_id,
        object_id
    ]

    add_case("duplicate_object", plan, False)

    # Case 7: Incorrect aspect ratio

    plan = deepcopy(base)

    plan["aspect_ratio"] = (
        "1:1"
        if base["aspect_ratio"] != "1:1"
        else "9:16"
    )

    add_case("wrong_aspect_ratio", plan, False)

    # Case 8: Empty selection is structurally valid

    plan = deepcopy(base)
    plan["selected_objects"] = []

    add_case("empty_selection", plan, True)

    return cases


# -----------------------------------------
# 4. Execute benchmark
# -----------------------------------------

def run_benchmark():

    builder = ContextBuilder()

    original_schema = deepcopy(PLAN_SCHEMA)

    results = []

    total_contexts = 0
    total_tests = 0
    passed_tests = 0

    valid_accepted = 0
    invalid_rejected = 0

    total_schema_time = 0.0
    total_validation_time = 0.0

    empty_candidate_contexts = 0
    insufficient_count_contexts = 0

    benchmark_start = time.perf_counter()

    for intent in TEST_INTENTS:

        print("\n" + "=" * 60)

        print(
            "INSTRUCTION:",
            intent.original_instruction
        )

        for scene_id in sorted(builder.scenes):

            context = builder.build_scene_context(
                scene_id,
                intent
            )

            total_contexts += 1

            start = time.perf_counter()

            schema = build_dynamic_schema(
                context
            )

            schema_time = (
                time.perf_counter() - start
            )

            total_schema_time += schema_time

            eligible_ids = get_eligible_object_ids(
                context
            )

            if not eligible_ids:

                empty_candidate_contexts += 1

            if (
                intent.subject_count is not None

                and len(eligible_ids) <
                    intent.subject_count
            ):

                insufficient_count_contexts += 1

            scene_results = []

            for case in create_validation_cases(
                context
            ):

                start = time.perf_counter()

                validation = validate_dynamic_plan(
                    case["plan"],
                    context
                )

                elapsed = (
                    time.perf_counter() - start
                )

                total_validation_time += elapsed

                total_tests += 1

                actual_valid = validation["valid"]

                expected_valid = case[
                    "expected_valid"
                ]

                passed = (
                    actual_valid == expected_valid
                )

                if passed:

                    passed_tests += 1

                if expected_valid and actual_valid:

                    valid_accepted += 1

                if not expected_valid and not actual_valid:

                    invalid_rejected += 1

                scene_results.append({

                    "name": case["name"],

                    "expected_valid": expected_valid,

                    "actual_valid": actual_valid,

                    "passed": passed,

                    "validation_time": round(
                        elapsed, 8
                    ),

                    "errors": validation["errors"]

                })

            scene_passed = sum(
                test["passed"]
                for test in scene_results
            )

            print(

                f"Scene {scene_id} | "

                f"Eligible IDs: {eligible_ids} | "

                f"Tests: {scene_passed}/"

                f"{len(scene_results)}"

            )

            results.append({

                "instruction":
                    intent.original_instruction,

                "scene_id": scene_id,

                "eligible_object_ids":
                    eligible_ids,

                "eligible_object_count":
                    len(eligible_ids),

                "requested_subject_count":
                    intent.subject_count,

                "schema_generation_time":
                    round(schema_time, 8),

                "schema": schema,

                "tests": scene_results

            })

    # Verify that the base schema was not modified

    base_schema_unchanged = (
        PLAN_SCHEMA == original_schema
    )

    assert base_schema_unchanged, (
        "Base schema was unexpectedly modified"
    )

    summary = {

        "total_scenes": len(builder.scenes),

        "total_intents": len(TEST_INTENTS),

        "total_dynamic_schemas": total_contexts,

        "total_validation_tests": total_tests,

        "passed_tests": passed_tests,

        "failed_tests": total_tests - passed_tests,

        "test_pass_percent": round(
            passed_tests / total_tests * 100,
            4
        ),

        "valid_plans_accepted": valid_accepted,

        "invalid_plans_rejected": invalid_rejected,

        "empty_candidate_contexts":
            empty_candidate_contexts,

        "insufficient_count_contexts":
            insufficient_count_contexts,

        "average_schema_generation_ms": round(
            total_schema_time /
            total_contexts * 1000,
            6
        ),

        "average_validation_ms": round(
            total_validation_time /
            total_tests * 1000,
            6
        ),

        "base_schema_unchanged":
            base_schema_unchanged,

        "total_benchmark_time": round(
            time.perf_counter() -
            benchmark_start,
            6
        )

    }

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

    print("DYNAMIC SCHEMA BENCHMARK SUMMARY")

    print(json.dumps(summary, indent=4))

    print("\nReport saved:", OUTPUT_PATH)


if __name__ == "__main__":

    run_benchmark()
