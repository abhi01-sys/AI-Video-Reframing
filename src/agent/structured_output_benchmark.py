import json
import time
from pathlib import Path
from collections import Counter


OUTPUT_DIR = Path("output")
OUTPUT_PATH = OUTPUT_DIR / "structured_output_benchmark.json"

REPORT_FILES = {
    "base_schema": "plan_schema_test.json",
    "dynamic_schema": "dynamic_schema_test.json",
    "scene_planner": "scene_planner_test.json",
    "semantic_validation": "semantic_validation_test.json",
    "edge_cases": "edge_case_test.json"
}


# ==================================================
# 1. REPORT LOADING
# ==================================================

def load_report(filename):

    path = OUTPUT_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Benchmark report missing: {path}"
        )

    with path.open("r", encoding="utf-8-sig") as file:
        report = json.load(file)

    if not isinstance(report, dict):
        raise ValueError(
            f"Invalid report format: {path}"
        )

    return report


def load_all_reports():

    reports = {}

    for name, filename in REPORT_FILES.items():

        reports[name] = load_report(filename)

        print(f"[LOADED] {filename}")

    return reports


# ==================================================
# 2. MATHEMATICAL HELPER FUNCTIONS
# ==================================================

def percentage(numerator, denominator):

    if denominator == 0:
        return None

    return round(
        numerator / denominator * 100,
        4
    )


def reduction_percent(old, new):

    if old == 0:
        return None

    return round(
        (old - new) / old * 100,
        4
    )


# ==================================================
# 3. SCHEMA BENCHMARK
# ==================================================

def benchmark_schema(reports):

    base = reports["base_schema"]
    dynamic = reports["dynamic_schema"]["summary"]

    return {

        "base_schema_summary": base.get("summary"),

        "dynamic_schema": {

            "total_schemas":
                dynamic["total_dynamic_schemas"],

            "total_tests":
                dynamic["total_validation_tests"],

            "passed_tests":
                dynamic["passed_tests"],

            "failed_tests":
                dynamic["failed_tests"],

            "pass_percent":
                dynamic["test_pass_percent"],

            "valid_plans_accepted":
                dynamic["valid_plans_accepted"],

            "invalid_plans_rejected":
                dynamic["invalid_plans_rejected"],

            "average_schema_generation_ms":
                dynamic["average_schema_generation_ms"],

            "average_validation_ms":
                dynamic["average_validation_ms"],

            "base_schema_unchanged":
                dynamic["base_schema_unchanged"]
        }
    }


# ==================================================
# 4. LLM GENERATION BENCHMARK
# ==================================================

def benchmark_llm_generation(reports):

    summary = reports["scene_planner"]["summary"]

    total = summary["total_tests"]

    structural = summary[
        "structural_success_percent"
    ]

    behavioural = summary[
        "behavior_test_pass_percent"
    ]

    prompt_tokens = summary[
        "total_prompt_tokens"
    ]

    completion_tokens = summary[
        "total_completion_tokens"
    ]

    return {

        "model":
            summary["model"],

        "total_requests":
            total,

        "structural_success_percent":
            structural,

        "behavior_success_percent":
            behavioural,

        "structural_behavior_gap_pp":
            round(structural - behavioural, 4),

        "expected_field_accuracy_percent":
            summary["expected_field_accuracy_percent"],

        "total_prompt_tokens":
            prompt_tokens,

        "total_completion_tokens":
            completion_tokens,

        "total_tokens":
            prompt_tokens + completion_tokens,

        "average_tokens_per_request":
            round(
                (prompt_tokens + completion_tokens)
                / total,
                4
            ) if total else None,

        "average_inference_latency":
            summary["average_inference_latency"],

        "generation_throughput":
            summary["generation_throughput"],

        "total_benchmark_time":
            summary["total_benchmark_time"],

        "status_distribution":
            summary["status_distribution"]
    }


# ==================================================
# 5. VALIDATOR ROBUSTNESS BENCHMARK
# ==================================================

def benchmark_validator(reports):

    report = reports["edge_cases"]

    summary = report["summary"]
    results = report["results"]

    structural_rejections = 0
    semantic_rejections = 0

    accepted_plans = 0
    accepted_terminal_responses = 0

    accepted_statuses = Counter()
    unexpected_results = []

    for result in results:

        structural = (
            result.get("structural_validation") or {}
        )

        semantic = (
            result.get("semantic_validation") or {}
        )

        # Record validator exceptions

        if result.get("exception") is not None:

            unexpected_results.append(result["name"])
            continue

        # Record unexpected test outcomes

        if not result["test_passed"]:

            unexpected_results.append(result["name"])

        # Analyze invalid plan rejection

        if not result["expected_valid"]:

            if structural.get("valid") is False:

                structural_rejections += 1

            elif semantic.get("valid") is False:

                semantic_rejections += 1

        # Analyze accepted responses

        if result["actual_valid"] is True:

            status = result["plan"]["status"]

            accepted_statuses[status] += 1

            if status == "planned":

                accepted_plans += 1

            else:

                accepted_terminal_responses += 1

    invalid_count = summary[
        "expected_invalid_plans"
    ]

    return {

        "total_tests":
            summary["total_tests"],

        "passed_tests":
            summary["passed_tests"],

        "validator_crashes":
            summary["validator_crashes"],

        "structural_rejections":
            structural_rejections,

        "additional_semantic_rejections":
            semantic_rejections,

        "semantic_contribution_percent":
            percentage(
                semantic_rejections,
                invalid_count
            ),

        "accepted_planning_proposals":
            accepted_plans,

        "accepted_terminal_responses":
            accepted_terminal_responses,

        "accepted_status_distribution":
            dict(accepted_statuses),

        "classification_metrics":
            summary["classification_metrics"],

        "average_validation_ms":
            summary["average_validation_ms"],

        "semantic_violation_distribution":
            summary["semantic_violation_distribution"],

        "unexpected_results":
            unexpected_results
    }


# ==================================================
# 6. OPTIMIZATION BENCHMARK
# ==================================================

def benchmark_optimization(reports):

    baseline = reports["scene_planner"]["summary"]

    validated = reports["semantic_validation"][
        "live_benchmark"
    ]["summary"]

    old_time = baseline["total_benchmark_time"]
    new_time = validated["total_benchmark_time"]

    old_calls = baseline["total_tests"]
    new_calls = validated["llm_planning_paths"]

    old_tokens = (
        baseline["total_prompt_tokens"]
        + baseline["total_completion_tokens"]
    )

    new_tokens = (
        validated["total_prompt_tokens"]
        + validated["total_completion_tokens"]
    )

    return {

        "baseline_llm_calls":
            old_calls,

        "validated_llm_paths":
            new_calls,

        "avoided_llm_calls":
            old_calls - new_calls,

        "llm_call_reduction_percent":
            reduction_percent(old_calls, new_calls),

        "baseline_time_seconds":
            old_time,

        "validated_time_seconds":
            new_time,

        "time_saved_seconds":
            round(old_time - new_time, 4),

        "time_reduction_percent":
            reduction_percent(old_time, new_time),

        "speedup_factor":
            round(old_time / new_time, 4)
            if new_time > 0 else None,

        "baseline_total_tokens":
            old_tokens,

        "validated_total_tokens":
            new_tokens,

        "tokens_saved":
            old_tokens - new_tokens,

        "token_reduction_percent":
            reduction_percent(old_tokens, new_tokens),

        "baseline_behavior_percent":
            baseline["behavior_test_pass_percent"],

        "validated_original_behavior_percent":
            validated["original_behavior_pass_percent"],

        "validated_behavior_percent":
            validated["validated_behavior_pass_percent"],

        "accepted_llm_plans":
            validated["accepted_llm_plans"],

        "rejected_llm_plans":
            validated["rejected_llm_plans"],

        "accepted_deterministic_responses":
            validated["accepted_deterministic_responses"],

        "average_precondition_ms":
            validated["average_precondition_ms"],

        "average_semantic_validation_ms":
            validated["average_semantic_validation_ms"]
    }


# ==================================================
# 7. BOTTLENECK ANALYSIS
# ==================================================

def analyze_bottlenecks(reports):

    replay = reports["semantic_validation"][
        "offline_replay"
    ]["summary"]

    live = reports["semantic_validation"][
        "live_benchmark"
    ]["summary"]

    violations = Counter(
        live["violation_distribution"]
    )

    total_llm = live["llm_planning_paths"]

    accepted_llm = live["accepted_llm_plans"]

    return {

        "baseline_replayed_plans":
            replay["total_replayed"],

        "baseline_rejected_plans":
            replay["rejected"],

        "baseline_violation_distribution":
            replay["violation_distribution"],

        "live_violation_distribution":
            dict(violations),

        "most_common_live_violations": [

            {
                "rule": rule,
                "count": count
            }

            for rule, count
            in violations.most_common(5)
        ],

        "llm_plan_acceptance_percent":
            percentage(
                accepted_llm,
                total_llm
            ),

        "llm_plan_rejection_percent":
            percentage(
                total_llm - accepted_llm,
                total_llm
            ),

        "generation_bottleneck_detected":
            accepted_llm < total_llm
    }


# ==================================================
# 8. BENCHMARK CONSISTENCY VALIDATION
# ==================================================

def verify_benchmark_consistency(reports):

    dynamic = reports["dynamic_schema"]["summary"]

    planner = reports["scene_planner"]["summary"]

    live = reports["semantic_validation"][
        "live_benchmark"
    ]["summary"]

    edge = reports["edge_cases"]["summary"]

    metrics = edge["classification_metrics"]

    checks = {

        "dynamic_test_count_consistent": (

            dynamic["passed_tests"]
            + dynamic["failed_tests"]
            == dynamic["total_validation_tests"]
        ),

        "planner_test_count_consistent": (

            planner["structurally_valid_plans"]
            + planner["structurally_invalid_or_failed"]
            == planner["total_tests"]
        ),

        "validated_request_count_consistent": (

            live["llm_planning_paths"]
            + live["deterministic_responses"]
            == live["total_tests"]
        ),

        "validated_acceptance_count_consistent": (

            live["semantically_accepted"]
            + live["semantically_rejected"]
            == live["total_tests"]
        ),

        "edge_test_count_consistent": (

            edge["passed_tests"]
            + edge["failed_tests"]
            == edge["total_tests"]
        ),

        "confusion_matrix_consistent": (

            metrics["true_positive"]
            + metrics["true_negative"]
            + metrics["false_positive"]
            + metrics["false_negative"]
            + edge["validator_crashes"]
            == edge["total_tests"]
        ),

        "comparison_request_count_equal": (

            planner["total_tests"]
            == live["total_tests"]
        ),

        "base_schema_preserved":
            dynamic["base_schema_unchanged"]
    }

    return {

        "total_checks":
            len(checks),

        "passed_checks":
            sum(checks.values()),

        "all_checks_passed":
            all(checks.values()),

        "checks":
            checks
    }


# ==================================================
# 9. MAIN BENCHMARK PIPELINE
# ==================================================

def main():

    start = time.perf_counter()

    print("=" * 60)
    print("STRUCTURED OUTPUT BENCHMARK")
    print("=" * 60)

    # Load existing benchmark reports

    reports = load_all_reports()

    # Verify report consistency

    consistency = verify_benchmark_consistency(
        reports
    )

    if not consistency["all_checks_passed"]:

        print(json.dumps(consistency, indent=4))

        raise ValueError(
            "Benchmark consistency checks failed."
        )

    # Generate consolidated report

    report = {

        "schema_version": "1.0",

        "source_reports": REPORT_FILES,

        "evaluation_method":
            "Offline aggregation of existing benchmarks",

        "new_llm_calls": 0,

        "consistency_checks":
            consistency,

        "schema_benchmark":
            benchmark_schema(reports),

        "llm_generation_benchmark":
            benchmark_llm_generation(reports),

        "validator_benchmark":
            benchmark_validator(reports),

        "optimization_benchmark":
            benchmark_optimization(reports),

        "bottleneck_analysis":
            analyze_bottlenecks(reports),

        "limitations": [

            "Benchmarks use a limited video dataset.",

            "Validator accuracy is test-suite specific.",

            "Accepted terminal responses are not "
            "executable camera plans.",

            "Temporal and geometric feasibility "
            "remain unverified.",

            "Performance comparison is not a "
            "controlled ablation study.",

            "No new model inference was performed."
        ]
    }

    report["aggregation_time_seconds"] = round(
        time.perf_counter() - start,
        6
    )

    # Create output directory

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save final benchmark report

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Display benchmark results

    for name, data in report.items():

        print("\n" + "=" * 60)
        print(name.upper())
        print("=" * 60)

        print(json.dumps(data, indent=4))

    print("\nReport saved:", OUTPUT_PATH)


if __name__ == "__main__":

    main()