import json
import time
import hashlib

from pathlib import Path
from datetime import datetime, timezone

# ==========================================
# 1. CONFIGURATION
# ==========================================

OUTPUT_DIR = Path("output")

SOURCE_FILES = {
    "module_evaluation":
        "subject_selection_evaluation.json",

    "comparative_reasoning":
        "hybrid_reasoning_benchmark.json",

    "threshold_sensitivity":
        "routing_threshold_benchmark.json",

    "robustness_dry_run":
        "ambiguity_robustness_dry_run.json",

    "robustness_live":
        "ambiguity_robustness_benchmark.json"
}

JSON_PATH = (
    OUTPUT_DIR / "final_subject_selection_report.json"
)

MARKDOWN_PATH = (
    OUTPUT_DIR / "final_subject_selection_report.md"
)

DEFAULT_THRESHOLD = 0.05

# ==========================================
# 2. LOAD BENCHMARK REPORTS
# ==========================================

def load_reports():

    reports = {}
    provenance = {}

    for name, filename in SOURCE_FILES.items():

        path = OUTPUT_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Required benchmark missing: {path}"
            )

        raw = path.read_bytes()

        reports[name] = json.loads(
            raw.decode("utf-8-sig")
        )

        provenance[name] = {
            "filename": str(path),
            "size_bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest()
        }

    return reports, provenance

# ==========================================
# 3. RECOUNT STORED EXPERIMENT CHECKS
# ==========================================

def recount_records(records):

    total_checks = 0
    passed_checks = 0
    passed_experiments = 0
    inconsistent_records = []

    for index, record in enumerate(records):

        checks = record["checks"]

        if not checks:
            raise ValueError(
                f"Empty validation checks: {index}"
            )

        if not all(
            type(value) is bool
            for value in checks.values()
        ):
            raise ValueError(
                "Validation checks must be boolean."
            )

        passed = all(checks.values())

        total_checks += len(checks)
        passed_checks += sum(checks.values())
        passed_experiments += int(passed)

        if record["passed"] != passed:

            inconsistent_records.append(
                record.get("test_id", index)
            )

    return {
        "total_experiments": len(records),
        "passed_experiments": passed_experiments,
        "total_checks": total_checks,
        "passed_checks": passed_checks,
        "inconsistent_records": inconsistent_records
    }

# ==========================================
# 4. VALIDATE CONSOLIDATED MODULE REPORT
# ==========================================

def evaluate_modules(report):

    summary = report["summary"]

    if not summary["aggregation_ready"]:

        raise RuntimeError(
            "Module evaluation is outdated or incomplete. "
            "Rerun subject_selection_evaluator first."
        )

    rows = []

    for module in report["module_results"]:

        for section in module["metric_sections"]:

            rows.append({
                "module": module["module"],
                "status": module["status"],
                "source_section": section[
                    "source_section"
                ],
                "metrics": section["metrics"]
            })

    checks = {

        "aggregation_ready":
            summary["aggregation_ready"] is True,

        "eight_modules_present":
            len(report["module_results"]) == 8,

        "unique_modules":
            len({
                module["module"]
                for module in report["module_results"]
            }) == 8,

        "all_modules_reported_passes":
            summary["modules_with_reported_passes"] == 8,

        "all_module_statuses_passed":
            all(
                module["status"]
                == "reported_metrics_passed"
                for module in report["module_results"]
            ),

        "all_reported_metrics_passed":
            all(
                metric["total"] > 0
                and metric["passed"] == metric["total"]
                for row in rows
                for metric in row["metrics"].values()
            ),

        "no_analysis_errors":
            not report["analysis_errors"],

        "comparative_recount_consistent":
            report["independent_live_check_recount"][
                "consistent"
            ] is True
    }

    return {
        "summary": summary,
        "module_metrics": rows,
        "checks": checks,
        "passed": all(checks.values())
    }

# ==========================================
# 5. COMPARATIVE ARCHITECTURE ANALYSIS
# ==========================================

def evaluate_architectures(report):

    strategies = report["strategy_summaries"]

    baseline = strategies["llm_first"]
    hybrid = strategies["hybrid"]

    baseline_calls = baseline["llm_call_attempts"]
    hybrid_calls = hybrid["llm_call_attempts"]

    baseline_tokens = (
        baseline["total_prompt_tokens"]
        + baseline["total_completion_tokens"]
    )

    hybrid_tokens = (
        hybrid["total_prompt_tokens"]
        + hybrid["total_completion_tokens"]
    )

    baseline_time = baseline[
        "total_reasoning_seconds"
    ]

    hybrid_time = hybrid[
        "total_reasoning_seconds"
    ]

    optimization = {

        "llm_calls_avoided":
            baseline_calls - hybrid_calls,

        "llm_call_reduction_percent":
            (
                (baseline_calls - hybrid_calls)
                / baseline_calls * 100
                if baseline_calls else None
            ),

        "tokens_saved":
            baseline_tokens - hybrid_tokens,

        "token_reduction_percent":
            (
                (baseline_tokens - hybrid_tokens)
                / baseline_tokens * 100
                if baseline_tokens else None
            ),

        "reasoning_seconds_saved":
            baseline_time - hybrid_time,

        "reasoning_speedup":
            (
                baseline_time / hybrid_time
                if hybrid_time > 0 else None
            ),

        "reasoning_time_reduction_percent":
            (
                (baseline_time - hybrid_time)
                / baseline_time * 100
                if baseline_time > 0 else None
            )
    }

    agreement = report["decision_agreement"]

    checks = {

        "three_strategies_present":
            set(strategies) == {
                "deterministic_only",
                "llm_first",
                "hybrid"
            },

        "all_requests_passed":
            all(
                item["passed_tests"]
                == item["total_requests"]
                == 42
                for item in strategies.values()
            ),

        "zero_invalid_selections":
            all(
                item["invalid_selection_count"] == 0
                for item in strategies.values()
            ),

        "equal_selection_counts":
            len({
                item["selected_decisions"]
                for item in strategies.values()
            }) == 1,

        "complete_pairwise_agreement":
            len(agreement) == 3
            and all(
                item["total_comparisons"] == 42
                and item["matching_decisions"] == 42
                for item in agreement.values()
            ),

        "comparative_experiments_passed":
            report["summary"][
                "passed_reasoning_experiments"
            ]
            == report["summary"][
                "total_reasoning_experiments"
            ]
            == 126
    }

    return {
        "strategies": strategies,
        "optimization": optimization,
        "decision_agreement": agreement,
        "checks": checks,
        "passed": all(checks.values())
    }

# ==========================================
# 6. THRESHOLD SENSITIVITY ANALYSIS
# ==========================================

def evaluate_thresholds(report):

    summary = report["summary"]

    records = [

        record

        for experiment in report["experiments"]

        for record in experiment["records"]
    ]

    recount = recount_records(records)

    progression = report[
        "cross_threshold_validation"
    ]

    progression_checks = progression["checks"]

    thresholds = report["threshold_summaries"]

    baseline = next(
        item for item in thresholds
        if item["threshold"] == DEFAULT_THRESHOLD
    )

    checks = {

        "reported_benchmark_passed":
            summary["benchmark_passed"] is True,

        "experiment_count_consistent":
            recount["total_experiments"]
            == summary["total_routing_experiments"]
            == 462,

        "all_experiments_passed":
            recount["passed_experiments"]
            == recount["total_experiments"]
            == summary["passed_routing_experiments"],

        "individual_checks_consistent":
            recount["total_checks"]
            == recount["passed_checks"]
            == summary["total_individual_checks"]
            == summary["passed_individual_checks"],

        "record_statuses_consistent":
            not recount["inconsistent_records"],

        "cross_threshold_checks_passed":
            len(progression_checks) == 40
            and all(progression_checks.values()),

        "baseline_regression_passed":
            report["baseline_regression"]["passed"],

        "default_threshold_preserved":
            summary["baseline_threshold"]
            == DEFAULT_THRESHOLD,

        "zero_baseline_llm_routes":
            baseline["llm_routes"] == 0,

        "no_actual_inference":
            summary["actual_llm_calls"] == 0
            and summary["new_vision_inference_calls"] == 0
    }

    return {
        "summary": summary,
        "independent_recount": recount,
        "threshold_summaries": thresholds,
        "checks": checks,
        "passed": all(checks.values())
    }

# ==========================================
# 7. ROBUSTNESS ANALYSIS
# ==========================================

def evaluate_robustness(report, dry_run=False):

    summary = report["summary"]

    records = report["records"]

    recount = recount_records(records)

    expected_experiments = 13 if dry_run else 28
    expected_calls = 0 if dry_run else 15

    live_records = [
        record for record in records
        if record["expected_mode"] == "live"
    ]

    offline_records = [
        record for record in records
        if record["expected_mode"] != "live"
    ]

    actual_calls = sum(
        record["result"]["llm_calls"]
        for record in live_records
    )

    simulated_calls = sum(
        record["result"]["llm_calls"]
        for record in offline_records
    )

    prompt_tokens = sum(
        record["prompt_tokens"]
        for record in live_records
    )

    completion_tokens = sum(
        record["completion_tokens"]
        for record in live_records
    )

    preparation = report["preparation_checks"]

    checks = {

        "reported_benchmark_passed":
            summary["benchmark_passed"] is True,

        "expected_experiment_count":
            recount["total_experiments"]
            == expected_experiments,

        "all_experiments_passed":
            recount["passed_experiments"]
            == recount["total_experiments"]
            == summary["passed_experiments"],

        "individual_checks_consistent":
            recount["total_checks"]
            == recount["passed_checks"]
            == summary["total_individual_checks"]
            == summary["passed_individual_checks"],

        "record_statuses_consistent":
            not recount["inconsistent_records"],

        "preparation_passed":
            len(preparation) == 15
            and all(
                all(item["checks"].values())
                for item in preparation
            ),

        "actual_call_count_consistent":
            actual_calls
            == summary["actual_llm_calls"]
            == expected_calls,

        "simulated_call_count_consistent":
            simulated_calls
            == summary["simulated_provider_calls"]
            == 6,

        "token_counts_consistent":
            prompt_tokens
            == summary["total_prompt_tokens"]
            and completion_tokens
            == summary["total_completion_tokens"],

        "no_new_vision_inference":
            summary["new_vision_inference_calls"] == 0
    }

    consistency = {}
    top_rank_matches = 0

    if not dry_run:

        variants = [
            "repeated",
            "reversed_order",
            "positive_perturbation",
            "negative_perturbation"
        ]

        indexed = {
            (record["scene_id"], record["variant"]):
                record
            for record in live_records
        }

        def signature(record):

            result = record["result"]

            return (
                result["accepted"],
                result["decision_status"],
                tuple(sorted(
                    result["selected_objects"]
                ))
            )

        for variant in variants:

            comparable = 0
            matches = 0

            for scene_id in (1, 5, 7):

                baseline = indexed[
                    (scene_id, "baseline")
                ]

                current = indexed[
                    (scene_id, variant)
                ]

                if (
                    baseline["result"]["accepted"]
                    and current["result"]["accepted"]
                ):

                    comparable += 1

                    matches += int(
                        signature(baseline)
                        == signature(current)
                    )

            consistency[variant] = {

                "comparable_cases": comparable,

                "matching_decisions": matches,

                "agreement_percent": (
                    matches / comparable * 100
                    if comparable else None
                )
            }

        top_rank_matches = sum(

            record["result"]["selected_objects"]
            == [record["top_candidate"]]

            for record in live_records
        )

        checks["consistency_metrics_reproduced"] = all(

            item["matching_decisions"]
            == report["consistency_summary"][
                variant
            ]["matching_decisions"]

            and item["comparable_cases"]
            == report["consistency_summary"][
                variant
            ]["comparable_cases"]

            for variant, item in consistency.items()
        )

        checks["top_rank_agreement_reproduced"] = (
            top_rank_matches
            == summary["top_rank_agreement_count"]
        )

    return {

        "summary": summary,

        "independent_recount": recount,

        "recalculated_consistency": consistency,

        "top_rank_matches": top_rank_matches,

        "total_live_tokens":
            prompt_tokens + completion_tokens,

        "checks": checks,

        "passed": all(checks.values())
    }

# ==========================================
# 8. FINAL ENGINEERING DECISIONS
# ==========================================

def build_engineering_decisions():

    return {

        "reasoning_architecture": "hybrid",

        "default_routing_threshold":
            DEFAULT_THRESHOLD,

        "threshold_calibrated": False,

        "llm_model": "qwen2.5:3b",

        "subject_scoring_weights": {
            "visual_importance": 0.45,
            "tracking_coverage": 0.35,
            "semantic_similarity": 0.20
        },

        "group_scoring_weights": {
            "mean_subject_score": 0.60,
            "joint_temporal_coverage": 0.30,
            "minimum_subject_score": 0.10
        },

        "semantic_matching_thresholds": {
            "min_similarity": 0.20,
            "min_margin": 0.03,
            "min_observations": 2
        },

        "subject_identity_scope": "scene_local",

        "unsupported_attributes":
            "abstain_when_unverified",

        "invalid_llm_response":
            "fail_closed",

        "ground_truth_accuracy_verified": False,

        "geometric_feasibility_verified": False,

        "execution_feasibility": "pending",

        "rationale": (
            "Retain existing heuristic settings. "
            "Higher routing thresholds have not "
            "demonstrated improved selection quality "
            "on the evaluated video."
        )
    }

# ==========================================
# 9. GENERATE MARKDOWN REPORT
# ==========================================

def generate_markdown(report):

    architecture = report["evaluations"][
        "comparative_reasoning"
    ]

    optimization = architecture["optimization"]

    threshold = report["evaluations"][
        "threshold_sensitivity"
    ]

    robustness = report["evaluations"][
        "robustness_live"
    ]

    lines = [

        "# Final Subject Selection Evaluation",

        "",

        "**Project:** AI Video Reframing",

        "**Phase:** 9.6.7.4",

        f"**Generated:** {report['generated_at']}",

        f"**Validation passed:** "
        f"{report['summary']['report_validation_passed']}",

        "",

        "## 1. Executive Summary",

        "",

        "The subject selection pipeline combines "
        "deterministic scoring, temporal analysis, "
        "semantic matching and constrained LLM reasoning.",

        "",

        "## 2. Module Evaluation",

        "",

        "| Module | Section | Metric | Passed | Total |",

        "|---|---|---|---:|---:|"
    ]

    for row in report["evaluations"][
        "module_evaluation"
    ]["module_metrics"]:

        for name, metric in row["metrics"].items():

            lines.append(
                f"| {row['module']} "
                f"| {row['source_section']} "
                f"| {name} "
                f"| {metric['passed']} "
                f"| {metric['total']} |"
            )

    lines.extend([

        "",

        "## 3. Architecture Comparison",

        "",

        "| Strategy | Requests | Selections | "
        "LLM Calls | Reasoning Seconds |",

        "|---|---:|---:|---:|---:|"
    ])

    for name, item in architecture[
        "strategies"
    ].items():

        lines.append(
            f"| {name} "
            f"| {item['total_requests']} "
            f"| {item['selected_decisions']} "
            f"| {item['llm_call_attempts']} "
            f"| {item['total_reasoning_seconds']:.6f} |"
        )

    lines.extend([

        "",

        "### Computational Optimization",

        ""
    ])

    for name, value in optimization.items():

        formatted = (
            f"{value:.6f}"
            if isinstance(value, float)
            else str(value)
        )

        lines.append(
            f"- {name}: {formatted}"
        )

    lines.extend([

        "",

        "Speedup applies only to the measured "
        "reasoning stage, not end-to-end video processing.",

        "",

        "## 4. Threshold Sensitivity",

        "",

        "| Threshold | LLM Routes | Deterministic Routes |",

        "|---:|---:|---:|"
    ])

    for item in threshold["threshold_summaries"]:

        lines.append(
            f"| {item['threshold']:.3f} "
            f"| {item['llm_routes']} "
            f"| {item['deterministic_routes']} |"
        )

    lines.extend([

        "",

        "## 5. Ambiguity and Robustness",

        "",

        "| Experiment | Matches | Comparable | Agreement |",

        "|---|---:|---:|---:|"
    ])

    for name, item in robustness[
        "recalculated_consistency"
    ].items():

        agreement = item["agreement_percent"]

        agreement_text = (
            f"{agreement:.2f}%"
            if agreement is not None else "N/A"
        )

        lines.append(
            f"| {name} "
            f"| {item['matching_decisions']} "
            f"| {item['comparable_cases']} "
            f"| {agreement_text} |"
        )

    lines.extend([

        "",

        f"- Actual LLM calls: "
        f"{robustness['summary']['actual_llm_calls']}",

        f"- Total live tokens: "
        f"{robustness['total_live_tokens']}",

        f"- Average inference latency: "
        f"{robustness['summary']['average_inference_seconds']:.4f}s",

        "",

        "## 6. Engineering Decisions",

        "",

        "```json",

        json.dumps(
            report["engineering_decisions"],
            indent=4
        ),

        "```",

        "",

        "## 7. Limitations",

        ""
    ])

    for limitation in report["limitations"]:

        lines.append(f"- {limitation}")

    lines.extend([

        "",

        "## 8. Source Provenance",

        ""
    ])

    for name, source in report[
        "source_provenance"
    ].items():

        lines.append(
            f"- {name}: {source['filename']} "
            f"(SHA-256: {source['sha256']})"
        )

    lines.extend([

        "",

        "## 9. Conclusion",

        "",

        "The evaluated subject selection pipeline "
        "demonstrates consistent behaviour under the "
        "tested configurations. Ground-truth accuracy "
        "and rendering feasibility remain unverified.",

        "",

        "Next phase: Intelligent Layout and Camera Planning."
    ])

    return "\n".join(lines)

# ==========================================
# 10. MAIN EVALUATION
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 65)
    print("FINAL SUBJECT SELECTION EVALUATION")
    print("=" * 65)

    reports, provenance = load_reports()

    evaluations = {

        "module_evaluation":
            evaluate_modules(
                reports["module_evaluation"]
            ),

        "comparative_reasoning":
            evaluate_architectures(
                reports["comparative_reasoning"]
            ),

        "threshold_sensitivity":
            evaluate_thresholds(
                reports["threshold_sensitivity"]
            ),

        "robustness_dry_run":
            evaluate_robustness(
                reports["robustness_dry_run"],
                dry_run=True
            ),

        "robustness_live":
            evaluate_robustness(
                reports["robustness_live"]
            )
    }

    total_checks = sum(
        len(item["checks"])
        for item in evaluations.values()
    )

    passed_checks = sum(
        sum(item["checks"].values())
        for item in evaluations.values()
    )

    all_passed = all(
        item["passed"]
        for item in evaluations.values()
    )

    for name, item in evaluations.items():

        passed = sum(item["checks"].values())
        total = len(item["checks"])

        print(
            f"{name}: {passed}/{total}"
            f" | Passed: {item['passed']}"
        )

        for check, status in item["checks"].items():

            if not status:
                print(f"  FAILED: {check}")

    report = {

        "schema_version": "1.0",

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "project": "AI Video Reframing",

        "phase": "9.6.7.4",

        "summary": {

            "evaluation_sections":
                len(evaluations),

            "passed_evaluation_sections":
                sum(
                    item["passed"]
                    for item in evaluations.values()
                ),

            "total_report_validation_checks":
                total_checks,

            "passed_report_validation_checks":
                passed_checks,

            "report_validation_passed":
                all_passed,

            "new_llm_calls": 0,

            "new_vision_inference_calls": 0,

            "ready_for_layout_planning":
                all_passed,

            "evaluation_seconds":
                time.perf_counter() - start
        },

        "evaluations": evaluations,

        "engineering_decisions":
            build_engineering_decisions(),

        "source_provenance": provenance,

        "limitations": [

            "Experiments reuse evidence from one video.",

            "Stored checks are recounted rather than "
            "rerunning all original tests.",

            "Module-level metrics are reported results.",

            "Overlapping experiments are not combined "
            "into a global accuracy metric.",

            "Subject scores are heuristic and "
            "are not calibrated probabilities.",

            "Decision consistency is not semantic accuracy.",

            "LLM-generated explanations are not "
            "independently fact-checked.",

            "Repeated inference uses a fixed seed.",

            "Score perturbations do not reverse rankings.",

            "Natural LLM abstention remains unverified.",

            "Physical identity across scenes is unverified.",

            "Trajectory and group validation are partly "
            "performed after reasoning in benchmarks.",

            "Reasoning speedup excludes vision inference "
            "and rendering.",

            "Geometric and rendering feasibility "
            "remain pending."
        ]
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with JSON_PATH.open(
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

    MARKDOWN_PATH.write_text(
        generate_markdown(report),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("FINAL SUMMARY")
    print("=" * 65)

    print(json.dumps(
        report["summary"],
        indent=4
    ))

    print(f"\nJSON report: {JSON_PATH}")
    print(f"Markdown report: {MARKDOWN_PATH}")

    if not all_passed:
        raise SystemExit(1)

    return report

if __name__ == "__main__":

    main()