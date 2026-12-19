import json
import math
import time

from pathlib import Path
from collections import Counter


# ==========================================
# 1. CONFIGURATION
# ==========================================

OUTPUT_DIR = Path("output")

REPORT_PATH = (
    OUTPUT_DIR / "subject_selection_evaluation.json"
)

BENCHMARK_FILES = {
    "candidate_extraction":
        "candidate_extraction_test.json",

    "subject_scoring":
        "subject_scoring_test.json",

    "temporal_overlap":
        "temporal_overlap_test.json",

    "multi_subject_selection":
        "multi_subject_selection_test.json",

    "semantic_target_matching":
        "semantic_target_matching_test.json",

    "decision_routing":
        "decision_router_test.json",

    "constrained_llm_reasoning":
        "hybrid_reasoner_test.json",

    "comparative_reasoning":
        "hybrid_reasoning_benchmark.json"
}


# ==========================================
# 2. REPORT LOADING
# ==========================================

def load_json(path):

    if not path.is_file():
        raise FileNotFoundError(
            f"Benchmark file not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(
            f"Invalid report structure: {path}"
        )

    return data


# ==========================================
# 3. METRIC VALIDATION
# ==========================================

def validate_count(value, name):

    if type(value) is not int or value < 0:

        raise ValueError(
            f"Invalid count for {name}: {value}"
        )

    return value


def calculate_percentage(passed, total):

    validate_count(passed, "passed")
    validate_count(total, "total")

    if passed > total:

        raise ValueError(
            "Passed count exceeds total count."
        )

    if total == 0:
        return None

    return passed / total * 100


# ==========================================
# 4. RECOGNIZED METRIC PAIRS
# ==========================================

# Each pair represents an explicitly recognized
# total-count and passed-count naming convention.

METRIC_PAIRS = {

    "experiments": [

        ("total_tests", "passed_tests"),

        ("total_test_cases", "passed_test_cases"),

        ("total_experiments", "passed_experiments"),

        ("total_routing_tests", "passed_routing_tests"),

        ("total_reasoning_experiments", "passed_reasoning_experiments"),

        ("total_routing_experiments", "passed_routing_experiments"),

        ("total_evaluations", "passed_evaluations"),

        # Subject scoring
        ("total_ranking_experiments", "passed_ranking_experiments"),

        # Temporal overlap
        ("total_temporal_experiments", "passed_temporal_experiments"),

        # Multi-subject selection
        ("total_selection_experiments", "passed_selection_experiments"),

        # Semantic target matching
        ("total_matching_experiments", "passed_matching_experiments")
    ],

    "individual_checks": [

        ("total_individual_checks", "passed_individual_checks"),

        ("total_checks", "passed_checks"),

        ("total_validation_checks", "passed_validation_checks"),

        # Subject scoring checks
        ("total_ranking_checks", "passed_ranking_checks")
    ],

    "edge_cases": [

        ("total_edge_case_tests", "passed_edge_case_tests"),

        ("total_edge_cases", "passed_edge_cases")
    ],

    "reference_checks": [

        ("total_reference_checks", "passed_reference_checks"),

        ("total_reference_tests", "passed_reference_tests")
    ]
}
# ==========================================
# 5. EXTRACT METRIC PAIRS
# ==========================================

def extract_metric_pair(summary, aliases):

    matches = []

    for total_key, passed_key in aliases:

        if (
            total_key not in summary
            or passed_key not in summary
        ):
            continue

        total = validate_count(
            summary[total_key],
            total_key
        )

        passed = validate_count(
            summary[passed_key],
            passed_key
        )

        pass_percent = calculate_percentage(
            passed,
            total
        )

        matches.append({

            "total": total,
            "passed": passed,
            "failed": total - passed,
            "pass_percent": pass_percent,

            "source_keys": {
                "total": total_key,
                "passed": passed_key
            }
        })

    if not matches:
        return None

    signatures = {
        (item["total"], item["passed"])
        for item in matches
    }

    if len(signatures) > 1:

        raise ValueError(
            "Conflicting metric aliases detected."
        )

    return matches[0]


# ==========================================
# 6. LOCATE SUMMARY SECTIONS
# ==========================================

def find_summary_sections(
    data,
    path="root"
):

    sections = []

    if not isinstance(data, dict):
        return sections

    for key, value in data.items():

        if not isinstance(value, dict):
            continue

        current_path = f"{path}.{key}"

        if "summary" in key.lower():

            sections.append({
                "path": current_path,
                "data": value
            })

        sections.extend(
            find_summary_sections(
                value,
                current_path
            )
        )

    return sections


# ==========================================
# 7. EXTRACT MODULE METRICS
# ==========================================

def extract_module_metrics(data):

    sections = find_summary_sections(data)

    # Some reports store metrics at the root.
    sections.insert(0, {
        "path": "root",
        "data": data
    })

    extracted = []

    for section in sections:

        metrics = {}

        for metric_name, aliases in METRIC_PAIRS.items():

            metric = extract_metric_pair(
                section["data"],
                aliases
            )

            if metric is not None:

                metrics[metric_name] = metric

        if metrics:

            extracted.append({

                "source_section": section["path"],

                "metrics": metrics
            })

    return extracted


# ==========================================
# 8. EVALUATE ONE MODULE
# ==========================================

def evaluate_module(module_name, filename):

    path = OUTPUT_DIR / filename

    result = {

        "module": module_name,
        "source_file": str(path),

        "status": "pending",

        "metric_sections": [],

        "reported_summary": None,

        "warnings": [],

        "error": None
    }

    try:

        data = load_json(path)

        result["reported_summary"] = data.get(
            "summary"
        )

        sections = extract_module_metrics(data)

        result["metric_sections"] = sections

        if not sections:

            result["status"] = "unrecognized_metrics"

            result["warnings"].append(
                "No recognized metric pairs were found. "
                "Inspect the report schema before aggregation."
            )

            return result

        failures = []

        for section in sections:

            for metric_name, metric in (
                section["metrics"].items()
            ):

                if metric["failed"] > 0:

                    failures.append({

                        "section": section[
                            "source_section"
                        ],

                        "metric": metric_name,

                        "failed": metric["failed"]
                    })

        result["reported_failures"] = failures

        if failures:

            result["status"] = (
                "reported_failures"
            )

        elif not any(

            section["metrics"].get(
                "experiments", {}
            ).get("total", 0) > 0

            for section in sections
        ):

            result["status"] = (
                "partial_metric_coverage"
            )

        else:

            result["status"] = (
                "reported_metrics_passed"
            )

    except FileNotFoundError as error:

        result["status"] = "missing_file"
        result["error"] = str(error)

    except Exception as error:

        result["status"] = "invalid_report"

        result["error"] = (
            f"{type(error).__name__}: {error}"
        )

    return result


# ==========================================
# 9. COMPARATIVE REASONING METRICS
# ==========================================

def extract_comparative_metrics():

    path = (
        OUTPUT_DIR
        / BENCHMARK_FILES["comparative_reasoning"]
    )

    data = load_json(path)

    summaries = data["strategy_summaries"]

    strategy_metrics = {}

    for name in (
        "deterministic_only",
        "llm_first",
        "hybrid"
    ):

        summary = summaries[name]

        total = validate_count(
            summary["total_requests"],
            "total_requests"
        )

        passed = validate_count(
            summary["passed_tests"],
            "passed_tests"
        )

        strategy_metrics[name] = {

            "total_requests": total,

            "passed_tests": passed,

            "pass_percent": calculate_percentage(
                passed,
                total
            ),

            "selected_decisions": summary[
                "selected_decisions"
            ],

            "invalid_selection_count": summary[
                "invalid_selection_count"
            ],

            "llm_calls": summary[
                "llm_call_attempts"
            ],

            "prompt_tokens": summary[
                "total_prompt_tokens"
            ],

            "completion_tokens": summary[
                "total_completion_tokens"
            ],

            "reasoning_seconds": summary[
                "total_reasoning_seconds"
            ]
        }

    # Independently recalculate call and token reduction.

    baseline = strategy_metrics["llm_first"]
    hybrid = strategy_metrics["hybrid"]

    baseline_calls = baseline["llm_calls"]
    hybrid_calls = hybrid["llm_calls"]

    baseline_tokens = (
        baseline["prompt_tokens"]
        + baseline["completion_tokens"]
    )

    hybrid_tokens = (
        hybrid["prompt_tokens"]
        + hybrid["completion_tokens"]
    )

    optimization = {

        "llm_calls_avoided": (
            baseline_calls - hybrid_calls
        ),

        "llm_call_reduction_percent": (
            (baseline_calls - hybrid_calls)
            / baseline_calls * 100

            if baseline_calls else None
        ),

        "tokens_saved": (
            baseline_tokens - hybrid_tokens
        ),

        "token_reduction_percent": (
            (baseline_tokens - hybrid_tokens)
            / baseline_tokens * 100

            if baseline_tokens else None
        ),

        "reasoning_speedup": (

            baseline["reasoning_seconds"]
            / hybrid["reasoning_seconds"]

            if hybrid["reasoning_seconds"] > 0
            else None
        )
    }

    return {

        "strategy_metrics": strategy_metrics,

        "recalculated_optimization": optimization,

        "reported_decision_agreement": data[
            "decision_agreement"
        ]
    }


# ==========================================
# 10. RECOUNT LIVE VALIDATION CHECKS
# ==========================================

def recount_live_checks():

    path = (
        OUTPUT_DIR
        / BENCHMARK_FILES["comparative_reasoning"]
    )

    data = load_json(path)

    total_checks = 0
    passed_checks = 0

    total_experiments = 0
    passed_experiments = 0

    invalid_selections = 0

    strategy_counts = {}

    for strategy, records in (
        data["strategy_results"].items()
    ):

        local_checks = 0
        local_passed = 0

        seen_cases = set()

        for record in records:

            test_id = record["test_id"]

            if test_id in seen_cases:

                raise ValueError(
                    f"Duplicate case: {test_id}"
                )

            seen_cases.add(test_id)

            checks = record["evaluation"]["checks"]

            if not checks:

                raise ValueError(
                    f"Empty validation checks: {test_id}"
                )

            if any(
                type(value) is not bool
                for value in checks.values()
            ):

                raise ValueError(
                    f"Non-boolean check: {test_id}"
                )

            count = len(checks)
            passed = sum(checks.values())

            local_checks += count
            local_passed += passed

            total_experiments += 1

            accepted = record["result"]["accepted"]

            if all(checks.values()) and accepted:

                passed_experiments += 1

            if (
                record["result"]["selected_objects"]
                and not all(checks.values())
            ):

                invalid_selections += 1

        total_checks += local_checks
        passed_checks += local_passed

        strategy_counts[strategy] = {

            "experiments": len(records),

            "total_checks": local_checks,

            "passed_checks": local_passed,

            "case_ids": sorted(seen_cases)
        }

    summary = data["summary"]

    case_sets = [

        set(item["case_ids"])

        for item in strategy_counts.values()
    ]

    consistency_checks = {

        "experiment_count_matches": (
            total_experiments
            == summary["total_reasoning_experiments"]
        ),

        "passed_experiments_match": (
            passed_experiments
            == summary["passed_reasoning_experiments"]
        ),

        "total_checks_match": (
            total_checks
            == summary["total_individual_checks"]
        ),

        "passed_checks_match": (
            passed_checks
            == summary["passed_individual_checks"]
        ),

        "invalid_selections_match": (
            invalid_selections
            == summary["invalid_selection_count"]
        ),

        "same_cases_across_strategies": (
            bool(case_sets)
            and all(
                cases == case_sets[0]
                for cases in case_sets
            )
        )
    }

    return {

        "total_experiments": total_experiments,

        "passed_experiments": passed_experiments,

        "total_checks": total_checks,

        "passed_checks": passed_checks,

        "invalid_selections": invalid_selections,

        "strategy_counts": strategy_counts,

        "consistency_checks": consistency_checks,

        "consistent": all(
            consistency_checks.values()
        )
    }


# ==========================================
# 11. ROUTING MARGIN EXTRACTION
# ==========================================

def extract_routing_margins():

    path = (
        OUTPUT_DIR
        / BENCHMARK_FILES["comparative_reasoning"]
    )

    data = load_json(path)

    records = []

    for item in data["evidence_records"]:

        if item["intent_name"] != "single_person":
            continue

        margin = item["top_two_score_margin"]

        if margin is None:
            continue

        if (
            type(margin) not in (int, float)
            or not math.isfinite(margin)
            or not 0 <= margin <= 1
        ):

            raise ValueError(
                "Invalid subject score margin."
            )

        records.append({

            "scene_id": item["scene_id"],

            "eligible_candidates": item[
                "eligible_candidate_count"
            ],

            "top_candidate": item[
                "top_ranked_candidate_id"
            ],

            "top_score": item[
                "top_candidate_score"
            ],

            "score_margin": margin,

            "semantic_matching_status": item[
                "semantic_matching_status"
            ],

            "semantic_recommendation": item[
                "semantic_recommendation"
            ]
        })

    return records


# ==========================================
# 12. MAIN EVALUATION
# ==========================================

def main():

    start = time.perf_counter()

    module_results = []

    print("=" * 65)
    print("COMPREHENSIVE SUBJECT SELECTION EVALUATION")
    print("=" * 65)

    for module_name, filename in (
        BENCHMARK_FILES.items()
    ):

        result = evaluate_module(
            module_name,
            filename
        )

        module_results.append(result)

        print(
            f"\n{module_name}: "
            f"{result['status']}"
        )

        for section in result["metric_sections"]:

            print(
                f"  Section: "
                f"{section['source_section']}"
            )

            for name, metric in (
                section["metrics"].items()
            ):

                print(
                    f"    {name}: "
                    f"{metric['passed']}/"
                    f"{metric['total']}"
                )

        if result["error"]:
            print(f"  Error: {result['error']}")

    comparative = None
    recount = None
    margins = None

    analysis_errors = {}

    analyses = {

        "comparative_metrics":
            extract_comparative_metrics,

        "live_check_recount":
            recount_live_checks,

        "routing_margins":
            extract_routing_margins
    }

    analysis_results = {}

    for name, function in analyses.items():

        try:

            analysis_results[name] = function()

        except Exception as error:

            analysis_errors[name] = (
                f"{type(error).__name__}: {error}"
            )

    comparative = analysis_results.get(
        "comparative_metrics"
    )

    recount = analysis_results.get(
        "live_check_recount"
    )

    margins = analysis_results.get(
        "routing_margins"
    )

    status_counts = dict(Counter(

        result["status"]

        for result in module_results
    ))

    ready = (

        all(
            result["status"]
            == "reported_metrics_passed"

            for result in module_results
        )

        and not analysis_errors

        and recount is not None

        and recount["consistent"]

        and recount["invalid_selections"] == 0

        and recount["passed_experiments"]
        == recount["total_experiments"]
    )

    report = {

        "summary": {

            "total_modules": len(
                BENCHMARK_FILES
            ),

            "module_status_distribution": (
                status_counts
            ),

            "modules_with_reported_passes": (
                status_counts.get(
                    "reported_metrics_passed",
                    0
                )
            ),

            "aggregation_ready": ready,

            "new_llm_calls": 0,

            "new_vision_inference_calls": 0,

            "evaluation_seconds": (
                time.perf_counter() - start
            )
        },

        "module_results": module_results,

        "comparative_reasoning": comparative,

        "independent_live_check_recount": recount,

        "routing_margin_evidence": margins,

        "analysis_errors": analysis_errors,

        "limitations": [

            "Most module metrics are aggregated "
            "from previously reported summaries.",

            "Live comparative checks are independently "
            "recounted from stored boolean results.",

            "Stored checks are not equivalent to "
            "rerunning the original test functions.",

            "Nested summary sections may overlap.",

            "Experiment counts are not summed across "
            "modules to avoid double counting.",

            "Reported pass rates do not establish "
            "ground-truth semantic accuracy.",

            "Routing threshold sensitivity remains "
            "pending.",

            "Real-video ambiguous LLM escalation "
            "testing remains pending.",

            "Geometric and rendering feasibility "
            "remain unverified."
        ]
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with REPORT_PATH.open(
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

    print("\n" + "=" * 65)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 65)

    print(json.dumps(
        report["summary"],
        indent=4
    ))

    if recount is not None:

        print("\nIndependent live check recount:")

        print(
            f"Experiments: "
            f"{recount['passed_experiments']}/"
            f"{recount['total_experiments']}"
        )

        print(
            f"Checks: "
            f"{recount['passed_checks']}/"
            f"{recount['total_checks']}"
        )

        print(
            f"Consistent: "
            f"{recount['consistent']}"
        )

    if comparative is not None:

        print("\nRecalculated optimization:")

        print(json.dumps(
            comparative[
                "recalculated_optimization"
            ],
            indent=4
        ))

    if analysis_errors:

        print("\nAnalysis errors:")

        print(json.dumps(
            analysis_errors,
            indent=4
        ))

    print(f"\nReport saved: {REPORT_PATH}")

    if not ready:
        raise SystemExit(1)

    return report


if __name__ == "__main__":

    main()