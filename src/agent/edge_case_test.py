import os
import json
import time

from copy import deepcopy
from collections import Counter

from .context_builder import ContextBuilder
from .intent_schema import UserIntent
from .dynamic_schema import validate_dynamic_plan
from .semantic_validator import validate_semantic_plan


OUTPUT_PATH = "output/edge_case_test.json"


def make_intent(
    instruction,
    category="person",
    mode="single",
    count=1,
    query="a person",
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


def make_plan(
    scene_id,
    selected_objects,
    **overrides
):
    plan = {
        "scene_id": scene_id,
        "status": "planned",
        "selected_objects": selected_objects,
        "layout": "single_subject",
        "camera_strategy": "subject_tracking",
        "camera_motion": "smooth",
        "background_effect": "none",
        "aspect_ratio": "9:16",
        "reason": "Plan based on available evidence.",
        "warnings": []
    }

    plan.update(overrides)

    return plan


def terminal_plan(scene_id, status):

    return make_plan(
        scene_id,
        [],
        status=status,
        layout="none",
        camera_strategy="none",
        camera_motion="none",
        background_effect="none"
    )

def create_test_cases(builder):

    cases = []

    def add_case(
        name,
        context,
        plan,
        expected_valid,
        category
    ):
        cases.append({
            "name": name,
            "context": deepcopy(context),
            "plan": deepcopy(plan),
            "expected_valid": expected_valid,
            "category": category
        })

    # -----------------------------------
    # Scene contexts
    # -----------------------------------

    single = builder.build_scene_context(
        5,
        make_intent("Focus on a person.")
    )

    multiple = builder.build_scene_context(
        5,
        make_intent(
            "Keep both people visible.",
            mode="multiple",
            count=2
        )
    )

    insufficient = builder.build_scene_context(
        2,
        make_intent(
            "Keep both people visible.",
            mode="multiple",
            count=2
        )
    )

    missing = builder.build_scene_context(
        3,
        make_intent(
            "Focus on a chair.",
            category="chair",
            query="a chair"
        )
    )

    untracked = builder.build_scene_context(
        5,
        make_intent(
            "Focus on a chair.",
            category="chair",
            query="a chair"
        )
    )

    specific = builder.build_scene_context(
        5,
        make_intent(
            "Focus on a person wearing a red shirt.",
            mode="specific",
            query="a person wearing a red shirt"
        )
    )

    entire = builder.build_scene_context(
        5,
        make_intent(
            "Preserve the entire scene.",
            category="any",
            mode="all",
            count=None,
            query=None,
            preserve_context=True
        )
    )

    static = builder.build_scene_context(
        5,
        make_intent(
            "Focus on a person with a static camera.",
            camera_preference="static"
        )
    )

    blur = builder.build_scene_context(
        5,
        make_intent(
            "Focus on a person and blur the background.",
            background_effect="blur"
        )
    )

    square = builder.build_scene_context(
        5,
        make_intent(
            "Focus on a person in square format.",
            aspect_ratio="1:1"
        )
    )

    bench = builder.build_scene_context(
        5,
        make_intent(
            "Focus on a bench.",
            category="bench",
            query="a bench"
        )
    )

    # -----------------------------------
    # Valid plan templates
    # -----------------------------------

    single_plan = make_plan(
        5, ["S5_ID1"]
    )

    multi_plan = make_plan(
        5,
        ["S5_ID1", "S5_ID5"],
        layout="multi_subject",
        camera_strategy="group_tracking"
    )

    entire_plan = make_plan(
        5,
        [],
        layout="fit_with_blur",
        camera_strategy="static",
        camera_motion="static"
    )

    # -----------------------------------
    # Positive tests
    # -----------------------------------

    add_case(
        "valid_single_subject",
        single, single_plan,
        True, "positive"
    )

    add_case(
        "valid_multi_subject",
        multiple, multi_plan,
        True, "positive"
    )

    add_case(
        "valid_split_screen",
        multiple,
        dict(multi_plan, layout="split_screen"),
        True, "positive"
    )

    add_case(
        "valid_full_scene",
        entire, entire_plan,
        True, "positive"
    )

    add_case(
        "valid_static_camera",
        static,
        dict(
            single_plan,
            camera_strategy="static",
            camera_motion="static"
        ),
        True, "positive"
    )

    add_case(
        "valid_missing_target",
        missing,
        terminal_plan(3, "target_not_found"),
        True, "positive"
    )

    add_case(
        "valid_insufficient_count",
        insufficient,
        terminal_plan(2, "insufficient_evidence"),
        True, "positive"
    )

    add_case(
        "valid_untracked_target_response",
        untracked,
        terminal_plan(5, "insufficient_evidence"),
        True, "positive"
    )

    add_case(
        "valid_unverified_attribute_response",
        specific,
        terminal_plan(5, "insufficient_evidence"),
        True, "positive"
    )

    add_case(
        "valid_background_blur",
        blur,
        dict(single_plan, background_effect="blur"),
        True, "positive"
    )

    add_case(
        "valid_square_format",
        square,
        dict(single_plan, aspect_ratio="1:1"),
        True, "positive"
    )

    add_case(
        "valid_bench_selection",
        bench,
        make_plan(5, ["S5_ID3"]),
        True, "positive"
    )

    # -----------------------------------
    # Negative tests
    # -----------------------------------

    mutations = [

        (
            "invalid_scene_id",
            {"scene_id": 2}
        ),

        (
            "invalid_unknown_object",
            {"selected_objects": ["S5_ID999"]}
        ),

        (
            "invalid_cross_scene_object",
            {"selected_objects": ["S2_ID1"]}
        ),

        (
            "invalid_wrong_category",
            {"selected_objects": ["S5_ID3"]}
        ),

        (
            "invalid_rejected_track",
            {"selected_objects": ["S5_ID4"]}
        ),

        (
            "invalid_duplicate_objects",
            {"selected_objects": ["S5_ID1", "S5_ID1"]}
        ),

        (
            "invalid_empty_selection",
            {"selected_objects": []}
        ),

        (
            "invalid_missing_layout",
            {"layout": "none"}
        ),

        (
            "invalid_missing_strategy",
            {"camera_strategy": "none"}
        ),

        (
            "invalid_missing_motion",
            {"camera_motion": "none"}
        ),

        (
            "invalid_group_tracking",
            {"camera_strategy": "group_tracking"}
        ),

        (
            "invalid_split_screen",
            {"layout": "split_screen"}
        ),

        (
            "invalid_static_motion",
            {"camera_strategy": "static"}
        ),

        (
            "invalid_tracking_motion",
            {"camera_motion": "static"}
        ),

        (
            "invalid_aspect_ratio",
            {"aspect_ratio": "16:9"}
        ),

        (
            "invalid_unrequested_effect",
            {"background_effect": "remove"}
        ),

        (
            "invalid_unjustified_status",
            {"status": "unsupported"}
        ),

        (
            "invalid_fallback",
            {"status": "fallback"}
        )
    ]

    for name, changes in mutations:

        modified_plan = deepcopy(single_plan)

        modified_plan.update(changes)

        add_case(
            name,
            single,
            modified_plan,
            False,
            "negative"
        )

    # -----------------------------------
    # Edge cases
    # -----------------------------------

    add_case(
        "insufficient_subject_count",
        insufficient,
        make_plan(2, ["S2_ID1"]),
        False, "edge"
    )

    add_case(
        "unsupported_attribute_claim",
        specific,
        single_plan,
        False, "edge"
    )

    add_case(
        "missing_target_wrong_status",
        missing,
        terminal_plan(3, "unsupported"),
        False, "edge"
    )

    add_case(
        "untracked_target_wrong_status",
        untracked,
        terminal_plan(5, "target_not_found"),
        False, "edge"
    )

    add_case(
        "full_scene_wrong_layout",
        entire,
        single_plan,
        False, "edge"
    )

    add_case(
        "explicit_static_preference_violated",
        static,
        single_plan,
        False, "edge"
    )

    add_case(
        "missing_segmentation_evidence",
        blur,
        make_plan(
            5,
            ["S5_ID5"],
            background_effect="blur"
        ),
        False, "edge"
    )

    add_case(
        "terminal_response_with_subject",
        specific,
        dict(
            terminal_plan(5, "insufficient_evidence"),
            selected_objects=["S5_ID1"]
        ),
        False, "edge"
    )

    add_case(
        "terminal_response_with_active_layout",
        specific,
        dict(
            terminal_plan(5, "insufficient_evidence"),
            layout="single_subject"
        ),
        False, "edge"
    )

    add_case(
        "multiple_subjects_with_single_layout",
        multiple,
        dict(multi_plan, layout="single_subject"),
        False, "edge"
    )

    add_case(
        "multiple_subjects_with_single_tracking",
        multiple,
        dict(multi_plan, camera_strategy="subject_tracking"),
        False, "edge"
    )

    missing_field = deepcopy(single_plan)

    del missing_field["layout"]

    add_case(
        "missing_required_field",
        single,
        missing_field,
        False, "edge"
    )

    add_case(
        "unexpected_field",
        single,
        dict(single_plan, extra_field=True),
        False, "edge"
    )

    add_case(
        "null_response",
        single,
        None,
        False, "edge"
    )

    add_case(
        "empty_response",
        single,
        {},
        False, "edge"
    )

    add_case(
        "array_instead_of_object",
        single,
        [],
        False, "edge"
    )

    return cases

def calculate_metrics(tp, tn, fp, fn):

    def divide(a, b):
        return a / b if b else None

    return {
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,

        "accuracy": divide(
            tp + tn, tp + tn + fp + fn
        ),

        "precision": divide(tp, tp + fp),

        "recall": divide(tp, tp + fn),

        "specificity": divide(tn, tn + fp),

        "f1_score": divide(
            2 * tp, 2 * tp + fp + fn
        ),

        "false_acceptance_rate": divide(
            fp, fp + tn
        ),

        "false_rejection_rate": divide(
            fn, fn + tp
        )
    }

def run_benchmark():

    builder = ContextBuilder()

    cases = create_test_cases(builder)

    results = []
    violations = Counter()
    categories = Counter()

    tp = tn = fp = fn = 0
    crashes = 0

    start = time.perf_counter()

    for index, case in enumerate(cases, start=1):

        test_start = time.perf_counter()

        expected = case["expected_valid"]

        structural = None
        semantic = None
        actual = None
        error = None

        try:

            structural = validate_dynamic_plan(
                case["plan"],
                case["context"]
            )

            if structural["valid"]:

                semantic = validate_semantic_plan(
                    case["plan"],
                    case["context"]
                )

                actual = semantic["valid"]

                for violation in semantic["errors"]:

                    violations[violation["rule"]] += 1

            else:

                actual = False

            # Confusion matrix

            if expected and actual:
                tp += 1

            elif not expected and not actual:
                tn += 1

            elif not expected and actual:
                fp += 1

            else:
                fn += 1

        except Exception as exc:

            crashes += 1
            error = str(exc)

        passed = (
            error is None
            and actual == expected
        )

        elapsed = time.perf_counter() - test_start

        categories[case["category"]] += 1

        result = {
            "test_id": index,
            "name": case["name"],
            "category": case["category"],
            "expected_valid": expected,
            "actual_valid": actual,
            "test_passed": passed,
            "structural_validation": structural,
            "semantic_validation": semantic,
            "exception": error,
            "validation_time_ms": elapsed * 1000,
            "plan": case["plan"],
            "context": case["context"]
        }

        results.append(result)

        label = "PASS" if passed else "FAIL"

        print(
            f"[{label}] {index}/{len(cases)} | "
            f"{case['name']} | "
            f"Expected: {expected} | "
            f"Actual: {actual} | "
            f"{elapsed * 1000:.3f} ms"
        )

        if error:
            print("Exception:", error)

    total = len(results)

    passed_tests = sum(
        result["test_passed"]
        for result in results
    )

    metrics = calculate_metrics(
        tp, tn, fp, fn
    )

    summary = {
        "total_tests": total,
        "passed_tests": passed_tests,
        "failed_tests": total - passed_tests,

        "test_pass_percent": round(
            passed_tests / total * 100, 4
        ),

        "expected_valid_plans": sum(
            case["expected_valid"]
            for case in cases
        ),

        "expected_invalid_plans": sum(
            not case["expected_valid"]
            for case in cases
        ),

        "test_categories": dict(categories),

        "validator_crashes": crashes,

        "classified_tests": tp + tn + fp + fn,

        "classification_coverage_percent": round(
            (tp + tn + fp + fn) / total * 100,
            4
        ),

        "llm_calls": 0,

        "average_validation_ms": round(
            sum(
                result["validation_time_ms"]
                for result in results
            ) / total,
            6
        ),

        "semantic_violation_distribution":
            dict(violations),

        "classification_metrics": metrics,

        "total_benchmark_time": round(
            time.perf_counter() - start,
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

    print("EDGE CASE BENCHMARK SUMMARY")

    print(json.dumps(summary, indent=4))

    print("\nReport saved:", OUTPUT_PATH)

if __name__ == "__main__":

    run_benchmark()