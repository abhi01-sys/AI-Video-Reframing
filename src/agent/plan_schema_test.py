
import os
import json
import time

from copy import deepcopy

from .plan_schema import validate_plan_structure


OUTPUT_PATH = "output/plan_schema_test.json"


# -----------------------------------------
# 1. Reference valid plan
# -----------------------------------------

VALID_PLAN = {
    "scene_id": 5,
    "status": "planned",
    "selected_objects": [
        "S5_ID1",
        "S5_ID5"
    ],
    "layout": "multi_subject",
    "camera_strategy": "group_tracking",
    "camera_motion": "smooth",
    "background_effect": "none",
    "aspect_ratio": "9:16",
    "reason": "Both subjects have tracking evidence.",
    "warnings": []
}


# -----------------------------------------
# 2. Generate test cases
# -----------------------------------------

def create_test_cases():

    tests = []

    def add_test(name, plan, expected_valid):

        tests.append({
            "name": name,
            "plan": plan,
            "expected_valid": expected_valid
        })

    add_test(
        "valid_plan",
        deepcopy(VALID_PLAN),
        True
    )

    # Invalid field values

    invalid_values = [
        ("scene_id", "5"),
        ("scene_id", 0),
        ("scene_id", True),
        ("status", "unknown"),
        ("layout", "cinematic_rotation"),
        ("camera_strategy", "random_tracking"),
        ("camera_motion", "random"),
        ("background_effect", "replace"),
        ("aspect_ratio", "7:3"),
        ("selected_objects", "S5_ID1"),
        ("selected_objects", [123]),
        ("selected_objects", ["S5_ID1", "S5_ID1"]),
        ("reason", ""),
        ("warnings", "No warnings")
    ]

    for field, value in invalid_values:

        plan = deepcopy(VALID_PLAN)
        plan[field] = value

        add_test(
            f"invalid_{field}_{repr(value)}",
            plan,
            False
        )

    # Missing required field

    plan = deepcopy(VALID_PLAN)
    del plan["layout"]

    add_test(
        "missing_required_field",
        plan,
        False
    )

    # Unexpected field

    plan = deepcopy(VALID_PLAN)
    plan["unexpected_field"] = True

    add_test(
        "unexpected_field",
        plan,
        False
    )

    # Valid missing-target response

    plan = deepcopy(VALID_PLAN)

    plan.update({
        "status": "target_not_found",
        "selected_objects": [],
        "layout": "none",
        "camera_strategy": "none",
        "camera_motion": "none",
        "reason": "No matching subject evidence.",
        "warnings": ["Requested target unavailable."]
    })

    add_test(
        "valid_missing_target",
        plan,
        True
    )

    # Structurally valid but semantically invalid

    plan = deepcopy(VALID_PLAN)
    plan["selected_objects"] = ["S5_ID999"]

    add_test(
        "unknown_object_structural_only",
        plan,
        True
    )

    plan = deepcopy(VALID_PLAN)
    plan["selected_objects"] = ["S5_ID1"]

    add_test(
        "insufficient_subjects_structural_only",
        plan,
        True
    )

    return tests


# -----------------------------------------
# 3. Execute tests
# -----------------------------------------

def run_tests():

    tests = create_test_cases()

    results = []

    passed_tests = 0
    valid_accepted = 0
    invalid_rejected = 0

    total_expected_valid = 0
    total_expected_invalid = 0

    total_validation_time = 0.0

    benchmark_start = time.perf_counter()

    for test in tests:

        start = time.perf_counter()

        validation = validate_plan_structure(
            test["plan"]
        )

        elapsed = time.perf_counter() - start

        total_validation_time += elapsed

        actual_valid = validation["valid"]
        expected_valid = test["expected_valid"]

        passed = actual_valid == expected_valid

        if expected_valid:
            total_expected_valid += 1

            if actual_valid:
                valid_accepted += 1

        else:
            total_expected_invalid += 1

            if not actual_valid:
                invalid_rejected += 1

        if passed:
            passed_tests += 1

        result = {
            "name": test["name"],
            "plan": test["plan"],
            "expected_valid": expected_valid,
            "actual_valid": actual_valid,
            "test_passed": passed,
            "validation_time": round(elapsed, 8),
            "validation": validation
        }

        results.append(result)

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {test['name']}")

        for error in validation["errors"]:
            print(f"    {error['field']}: {error['message']}")


    # -----------------------------------------
    # 4. Calculate benchmark metrics
    # -----------------------------------------

    total_tests = len(tests)

    summary = {
        "total_tests": total_tests,

        "passed_tests": passed_tests,

        "failed_tests": total_tests - passed_tests,

        "test_pass_percent": round(
            passed_tests / total_tests * 100, 4
        ),

        "expected_structurally_valid": total_expected_valid,

        "expected_structurally_invalid": total_expected_invalid,

        "valid_plans_accepted": valid_accepted,

        "invalid_plans_rejected": invalid_rejected,

        "valid_acceptance_percent": round(
            valid_accepted / total_expected_valid * 100,
            4
        ),

        "invalid_rejection_percent": round(
            invalid_rejected / total_expected_invalid * 100,
            4
        ),

        "average_validation_time_ms": round(
            total_validation_time / total_tests * 1000,
            6
        ),

        "total_validation_time": round(
            total_validation_time, 8
        ),

        "total_benchmark_time": round(
            time.perf_counter() - benchmark_start, 8
        )
    }

    report = {
        "summary": summary,
        "results": results
    }

    os.makedirs("output", exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nPLAN SCHEMA BENCHMARK SUMMARY")

    print(json.dumps(summary, indent=4))

    print(f"\nReport saved: {OUTPUT_PATH}")


if __name__ == "__main__":

    run_tests()
