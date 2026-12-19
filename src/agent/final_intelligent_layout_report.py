import json
import math
import time
import hashlib

from pathlib import Path
from datetime import datetime, timezone


# ==========================================
# 1. CONFIGURATION
# ==========================================

OUTPUT = Path("output")

JSON_REPORT = (
    OUTPUT / "final_intelligent_layout_report.json"
)

MARKDOWN_REPORT = (
    OUTPUT / "final_intelligent_layout_report.md"
)

REPORTS = {
    "camera": {
        "file": "camera_movement_evaluation.json",
        "phase": "9.7.6.4",
        "success_flag": "camera_movement_evaluation_passed"
    },

    "context": {
        "file": "context_preservation_test.json",
        "phase": "9.7.7.1",
        "success_flag": "context_preservation_analysis_passed"
    },

    "background_blur": {
        "file": "background_blur_test.json",
        "phase": "9.7.7.2",
        "success_flag": None
    },

    "segmentation_effects": {
        "file": "segmentation_effects_test.json",
        "phase": "9.7.7.3",
        "success_flag": None
    },

    "layout_selection": {
        "file": "context_aware_layout_test.json",
        "phase": "9.7.7.4",
        "success_flag": "context_aware_selection_passed"
    },

    "effects_evaluation": {
        "file": "context_effects_evaluation.json",
        "phase": "9.7.7.5",
        "success_flag": "context_effects_evaluation_passed"
    },

    "comprehensive": {
        "file": "comprehensive_layout_evaluation.json",
        "phase": "9.7.8.1",
        "success_flag": "comprehensive_layout_evaluation_passed"
    },

    "sensitivity": {
        "file": "layout_weight_sensitivity.json",
        "phase": "9.7.8.2",
        "success_flag": "layout_weight_sensitivity_passed"
    },

    "robustness": {
        "file": "layout_robustness_benchmark.json",
        "phase": "9.7.8.3",
        "success_flag": "layout_robustness_passed"
    }
}

EPSILON = 1e-8


# ==========================================
# 2. GENERAL UTILITIES
# ==========================================

def calculate_percentage(numerator, denominator):

    if denominator == 0:
        return None

    return 100 * numerator / denominator


def format_number(value):

    if value is None:
        return "Unavailable"

    if isinstance(value, float):
        return f"{value:.4f}"

    return str(value)


def format_percent(value):

    if value is None:
        return "Unavailable"

    return f"{value:.2f}%"


def calculate_checksum(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def is_close(a, b):

    if a is None or b is None:
        return False

    return math.isclose(
        a,
        b,
        rel_tol=EPSILON,
        abs_tol=EPSILON
    )


# ==========================================
# 3. REPORT DISCOVERY
# ==========================================

def discover_report(expected_file, phase):

    expected_path = OUTPUT / expected_file

    if expected_path.exists():
        return expected_path

    # Recover reports with different filenames
    # by checking their recorded phase.
    matches = []

    for path in OUTPUT.glob("*.json"):

        try:

            data = json.loads(
                path.read_text(
                    encoding="utf-8-sig"
                )
            )

        except (
            OSError,
            UnicodeError,
            ValueError
        ):

            continue

        if not isinstance(data, dict):
            continue

        if data.get("phase") != phase:
            continue

        if not isinstance(
            data.get("summary"),
            dict
        ):
            continue

        matches.append(path)

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:

        raise ValueError(
            f"Multiple reports found for phase {phase}: "
            f"{matches}"
        )

    raise FileNotFoundError(
        f"Report not found: {expected_file}"
    )


# ==========================================
# 4. SUCCESS FLAG RESOLUTION
# ==========================================

def resolve_success_flag(summary, expected_flag):

    if expected_flag is not None:

        if expected_flag not in summary:

            raise KeyError(
                f"Missing success flag: {expected_flag}"
            )

        if type(summary[expected_flag]) is not bool:

            raise ValueError(
                f"Invalid success flag: {expected_flag}"
            )

        return expected_flag

    # Used only when the exact upstream
    # success flag name is not known.
    candidates = [

        key

        for key, value in summary.items()

        if key.endswith("_passed")

        and type(value) is bool
    ]

    if len(candidates) != 1:

        raise ValueError(
            "Cannot uniquely identify success flag: "
            f"{candidates}"
        )

    return candidates[0]


# ==========================================
# 5. LOAD AND VALIDATE REPORTS
# ==========================================

def load_reports():

    loaded = {}

    for name, config in REPORTS.items():

        path = discover_report(
            config["file"],
            config["phase"]
        )

        report = json.loads(
            path.read_text(
                encoding="utf-8-sig"
            )
        )

        if report.get("phase") != config["phase"]:

            raise ValueError(
                f"Incorrect phase in {path}"
            )

        summary = report.get("summary")

        if not isinstance(summary, dict):

            raise ValueError(
                f"Missing summary in {path}"
            )

        flag = resolve_success_flag(
            summary,
            config["success_flag"]
        )

        loaded[name] = {
            "path": str(path),
            "phase": config["phase"],
            "sha256": calculate_checksum(path),
            "success_flag": flag,
            "passed": summary[flag],
            "report": report
        }

        print(
            f"{config['phase']} | "
            f"{path.name} | "
            f"{'PASS' if summary[flag] else 'FAIL'}"
        )

    return loaded


# ==========================================
# 6. EXTRACT GEOMETRY METRICS
# ==========================================

def extract_geometry_metrics(reports):

    summary = reports[
        "comprehensive"
    ]["report"]["summary"]

    return {
        "trajectory_experiments":
            summary["experiments"],

        "passed_trajectory_experiments":
            summary["passed_experiments"],

        "total_frame_instances":
            summary["total_frame_instances"],

        "valid_geometry_frames":
            summary["valid_geometry_frames"],

        "missing_geometry_frames":
            summary["missing_geometry_frames"],

        "geometry_coverage_percent":
            summary["geometry_coverage"] * 100,

        "subject_assignments":
            summary["subject_assignments"],

        "preserved_assignments":
            summary["preserved_assignments"],

        "subject_preservation_percent":
            summary["subject_preservation_rate"] * 100,

        "source_retention_percent":
            summary[
                "source_retention_statistics"
            ]["mean"] * 100,

        "fallback_frames":
            summary["fallback_frames"],

        "fallback_rate_percent":
            summary["fallback_rate"] * 100,

        "visible_layout_switches":
            summary["visible_layout_switches"],

        "visible_transitions":
            summary["visible_transitions"],

        "layout_switch_rate_percent":
            summary["layout_switch_rate"] * 100,

        "geometry_errors":
            summary["geometry_errors"],

        "layout_distribution":
            summary["layout_distribution"]
    }


# ==========================================
# 7. EXTRACT CAMERA METRICS
# ==========================================

def extract_camera_metrics(reports):

    camera = reports[
        "camera"
    ]["report"]

    comprehensive = reports[
        "comprehensive"
    ]["report"]

    return {
        "selected_configuration":
            camera["selected_configuration"],

        "tracking_motion":
            comprehensive["summary"][
                "tracking_motion"
            ],

        "smoothing_comparison":
            camera.get("smoothing_comparison"),

        "hysteresis_comparison":
            camera.get("hysteresis_comparison"),

        "execution_verified": False
    }


# ==========================================
# 8. EXTRACT CONTEXT AND EFFECTS
# ==========================================

def extract_context_metrics(reports):

    context = reports[
        "context"
    ]["report"]["summary"]

    return {
        "context_analysis":
            context.get("aggregate_results"),

        "background_blur_summary":
            reports[
                "background_blur"
            ]["report"]["summary"],

        "segmentation_effects_summary":
            reports[
                "segmentation_effects"
            ]["report"]["summary"],

        "effects_evaluation_summary":
            reports[
                "effects_evaluation"
            ]["report"]["summary"]
    }


# ==========================================
# 9. EXTRACT SELECTION METRICS
# ==========================================

def extract_selection_metrics(reports):

    source = reports[
        "layout_selection"
    ]["report"]

    decisions = source["layout_decisions"]

    selected = sum(
        decision["selection_status"] == "selected"

        for decision in decisions
    )

    competitive = sum(
        len(decision["ranked_candidates"]) > 1

        for decision in decisions
    )

    return {
        "total_decisions": len(decisions),

        "successful_selections": selected,

        "abstentions":
            len(decisions) - selected,

        "selection_rate_percent":
            calculate_percentage(
                selected,
                len(decisions)
            ),

        "competitive_decisions": competitive,

        "weights":
            source["configuration"]["weights"]
    }


# ==========================================
# 10. EXTRACT SENSITIVITY METRICS
# ==========================================

def extract_sensitivity_metrics(reports):

    source = reports[
        "sensitivity"
    ]["report"]

    summary = source["summary"]

    return {
        "weight_configurations":
            summary["weight_configurations"],

        "total_experiments":
            summary["total_experiments"],

        "weight_sensitive_decisions":
            summary["weight_sensitive_decisions"],

        "weight_invariant_decisions":
            summary["weight_invariant_decisions"],

        "mean_grid_agreement_percent":
            summary["mean_grid_agreement_percent"],

        "minimum_grid_agreement_percent":
            summary["minimum_grid_agreement_percent"],

        "mean_competitive_agreement_percent":
            summary["mean_competitive_agreement_percent"],

        "constraint_violations":
            summary["constraint_violations"],

        "selected_configuration":
            source["selected_configuration"]
    }


# ==========================================
# 11. EXTRACT ROBUSTNESS METRICS
# ==========================================

def extract_robustness_metrics(reports):

    source = reports[
        "robustness"
    ]["report"]

    summary = source["summary"]

    return {
        "total_experiments":
            summary["total_experiments"],

        "noise_experiments":
            summary["noise_experiments"],

        "dropout_experiments":
            summary["dropout_experiments"],

        "shuffle_experiments":
            summary["shuffle_experiments"],

        "noise_agreement_percent":
            summary["noise_agreement_percent"],

        "shuffle_agreement_percent":
            summary["shuffle_agreement_percent"],

        "complete_evidence_loss_abstentions":
            summary[
                "complete_evidence_loss_abstentions"
            ],

        "constraint_violations":
            summary["constraint_violations"],

        "noise_summaries":
            source["noise_summaries"],

        "dropout_summaries":
            source["dropout_summaries"]
    }


# ==========================================
# 12. ASPECT RATIO COMPARISON
# ==========================================

def build_aspect_ratio_comparison(reports):

    source = reports[
        "comprehensive"
    ]["report"]

    comparison = {}

    for aspect_ratio, metrics in (
        source["aspect_ratio_summaries"].items()
    ):

        comparison[aspect_ratio] = {
            "experiments":
                metrics["experiments"],

            "geometry_coverage_percent":
                metrics["geometry_coverage"] * 100,

            "subject_preservation_percent":
                metrics[
                    "subject_preservation_rate"
                ] * 100,

            "source_retention_percent":
                metrics[
                    "source_retention_statistics"
                ]["mean"] * 100,

            "fallback_rate_percent":
                metrics["fallback_rate"] * 100,

            "layout_switch_rate_percent":
                metrics["layout_switch_rate"] * 100,

            "geometry_errors":
                metrics["geometry_errors"]
        }

    return comparison


# ==========================================
# 13. CROSS-STAGE VALIDATION
# ==========================================

def validate_final_report(
    reports,
    geometry,
    selection,
    sensitivity,
    robustness
):

    camera_summary = reports[
        "camera"
    ]["report"]["summary"]

    sensitivity_summary = reports[
        "sensitivity"
    ]["report"]["summary"]

    robustness_summary = reports[
        "robustness"
    ]["report"]["summary"]

    checks = {
        "all_upstream_reports_passed":
            all(
                report["passed"]
                for report in reports.values()
            ),

        "all_required_reports_loaded":
            len(reports) == len(REPORTS),

        "all_geometry_experiments_passed":
            geometry["trajectory_experiments"]
            == geometry["passed_trajectory_experiments"],

        "zero_geometry_errors":
            geometry["geometry_errors"] == 0,

        "frame_partition_consistency":
            geometry["total_frame_instances"]
            == (
                geometry["valid_geometry_frames"]
                + geometry["missing_geometry_frames"]
            ),

        "camera_frame_count_consistency":
            geometry["total_frame_instances"]
            == camera_summary["total_frame_instances"],

        "camera_active_frame_consistency":
            geometry["valid_geometry_frames"]
            == camera_summary["active_frame_instances"],

        "complete_subject_preservation":
            geometry["subject_assignments"] > 0

            and geometry["subject_assignments"]
            == geometry["preserved_assignments"],

        "geometry_coverage_consistency":
            is_close(
                geometry["geometry_coverage_percent"],
                calculate_percentage(
                    geometry["valid_geometry_frames"],
                    geometry["total_frame_instances"]
                )
            ),

        "layout_distribution_consistency":
            sum(
                geometry["layout_distribution"].values()
            ) == geometry["total_frame_instances"],

        "selection_partition_consistency":
            selection["total_decisions"]
            == (
                selection["successful_selections"]
                + selection["abstentions"]
            ),

        "sensitivity_decision_count_consistency":
            selection["total_decisions"]
            == sensitivity_summary["source_decisions"],

        "robustness_decision_count_consistency":
            selection["total_decisions"]
            == robustness_summary["source_decisions"],

        "sensitivity_experiment_count_consistency":
            sensitivity["total_experiments"]
            == (
                sensitivity["weight_configurations"]
                * selection["total_decisions"]
            ),

        "sensitivity_partition_consistency":
            selection["total_decisions"]
            == (
                sensitivity["weight_sensitive_decisions"]
                + sensitivity["weight_invariant_decisions"]
            ),

        "robustness_experiment_partition":
            robustness["total_experiments"]
            == (
                robustness["noise_experiments"]
                + robustness["dropout_experiments"]
                + robustness["shuffle_experiments"]
            ),

        "zero_sensitivity_constraint_violations":
            sensitivity["constraint_violations"] == 0,

        "zero_robustness_constraint_violations":
            robustness["constraint_violations"] == 0,

        "candidate_order_invariance":
            is_close(
                robustness["shuffle_agreement_percent"],
                100.0
            ),

        "complete_evidence_loss_abstention":
            robustness[
                "complete_evidence_loss_abstentions"
            ] == selection["total_decisions"],

        "baseline_weight_consistency":
            selection["weights"]
            == sensitivity[
                "selected_configuration"
            ]["weights"]
    }

    return {
        "total_checks": len(checks),

        "passed_checks": sum(checks.values()),

        "failed_checks": [
            name

            for name, passed in checks.items()

            if not passed
        ],

        "checks": checks,

        "passed": all(checks.values())
    }


# ==========================================
# 14. OFFLINE TESTS
# ==========================================

def run_offline_tests():

    tests = {
        "percentage_calculation":
            calculate_percentage(25, 100) == 25,

        "zero_denominator":
            calculate_percentage(0, 0) is None,

        "full_percentage":
            calculate_percentage(100, 100) == 100,

        "float_comparison":
            is_close(0.1 + 0.2, 0.3),

        "different_values":
            not is_close(0.1, 0.2),

        "missing_value_comparison":
            not is_close(None, 1),

        "number_formatting":
            format_number(1.23456) == "1.2346",

        "percentage_formatting":
            format_percent(88.8888) == "88.89%",

        "missing_percentage_formatting":
            format_percent(None) == "Unavailable",

        "explicit_success_flag":
            resolve_success_flag(
                {"benchmark_passed": True},
                "benchmark_passed"
            ) == "benchmark_passed",

        "automatic_success_flag":
            resolve_success_flag(
                {
                    "passed_checks": 100,
                    "benchmark_passed": True
                },
                None
            ) == "benchmark_passed"
    }

    try:

        resolve_success_flag(
            {
                "first_passed": True,
                "second_passed": True
            },
            None
        )

        tests["ambiguous_flag_rejected"] = False

    except ValueError:

        tests["ambiguous_flag_rejected"] = True

    try:

        resolve_success_flag(
            {"benchmark_passed": 1},
            "benchmark_passed"
        )

        tests["non_boolean_flag_rejected"] = False

    except ValueError:

        tests["non_boolean_flag_rejected"] = True

    for name, passed in tests.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    return tests


# ==========================================
# 15. GENERATE MARKDOWN DOCUMENTATION
# ==========================================

def generate_markdown(report):

    geometry = report["geometry"]

    selection = report["layout_selection"]

    sensitivity = report["sensitivity"]

    robustness = report["robustness"]

    validation = report["validation"]

    lines = [
        "# Final Intelligent Layout Planning Report",
        "",
        "## 1. Project Overview",
        "",
        "AI Video Reframing Agent",
        "",
        "Phase: 9.7.8.4",
        "",
        "This report aggregates layout planning, "
        "camera movement, context preservation, "
        "effects planning and robustness benchmarks.",
        "",
        "## 2. Geometry Evaluation",
        "",
        "| Metric | Result |",
        "|---|---:|"
    ]

    geometry_rows = {
        "Trajectory experiments":
            geometry["trajectory_experiments"],

        "Frame instances":
            geometry["total_frame_instances"],

        "Valid geometry frames":
            geometry["valid_geometry_frames"],

        "Missing geometry frames":
            geometry["missing_geometry_frames"],

        "Geometry coverage":
            format_percent(
                geometry["geometry_coverage_percent"]
            ),

        "Subject preservation":
            format_percent(
                geometry["subject_preservation_percent"]
            ),

        "Source retention":
            format_percent(
                geometry["source_retention_percent"]
            ),

        "Fallback rate":
            format_percent(
                geometry["fallback_rate_percent"]
            ),

        "Layout switch rate":
            format_percent(
                geometry["layout_switch_rate_percent"]
            ),

        "Geometry errors":
            geometry["geometry_errors"]
    }

    for name, value in geometry_rows.items():

        lines.append(
            f"| {name} | {value} |"
        )

    lines.extend([
        "",
        "## 3. Aspect Ratio Comparison",
        "",
        "| Ratio | Coverage | Preservation | "
        "Source retention | Fallback |",
        "|---|---:|---:|---:|---:|"
    ])

    for ratio, metrics in (
        report["aspect_ratio_comparison"].items()
    ):

        lines.append(
            f"| {ratio} | "
            f"{format_percent(metrics['geometry_coverage_percent'])} | "
            f"{format_percent(metrics['subject_preservation_percent'])} | "
            f"{format_percent(metrics['source_retention_percent'])} | "
            f"{format_percent(metrics['fallback_rate_percent'])} |"
        )

    lines.extend([
        "",
        "## 4. Camera Configuration",
        "",
        "```json",
        json.dumps(
            report["camera"]["selected_configuration"],
            indent=2
        ),
        "```",
        "",
        "## 5. Layout Selection",
        "",
        f"- Total decisions: "
        f"{selection['total_decisions']}",

        f"- Successful selections: "
        f"{selection['successful_selections']}",

        f"- Abstentions: "
        f"{selection['abstentions']}",

        f"- Competitive decisions: "
        f"{selection['competitive_decisions']}",
        "",
        "## 6. Layout Scoring Weights",
        "",
        "| Feature | Weight |",
        "|---|---:|"
    ])

    for feature, weight in selection["weights"].items():

        lines.append(
            f"| {feature} | {weight:.2f} |"
        )

    lines.extend([
        "",
        "## 7. Weight Sensitivity",
        "",
        f"- Configurations: "
        f"{sensitivity['weight_configurations']}",

        f"- Experiments: "
        f"{sensitivity['total_experiments']}",

        f"- Sensitive decisions: "
        f"{sensitivity['weight_sensitive_decisions']}",

        f"- Mean grid agreement: "
        f"{format_percent(sensitivity['mean_grid_agreement_percent'])}",

        f"- Constraint violations: "
        f"{sensitivity['constraint_violations']}",
        "",
        "## 8. Robustness Benchmark",
        "",
        f"- Experiments: "
        f"{robustness['total_experiments']}",

        f"- Noise agreement: "
        f"{format_percent(robustness['noise_agreement_percent'])}",

        f"- Order agreement: "
        f"{format_percent(robustness['shuffle_agreement_percent'])}",

        f"- Constraint violations: "
        f"{robustness['constraint_violations']}",
        "",
        "| Noise level | Agreement | Changes |",
        "|---|---:|---:|"
    ])

    for level, metrics in (
        robustness["noise_summaries"].items()
    ):

        lines.append(
            f"| {level} | "
            f"{format_percent(metrics['agreement_percent'])} | "
            f"{metrics['changed_decisions']} |"
        )

    lines.extend([
        "",
        "## 9. Cross-Stage Validation",
        "",
        f"Passed: {validation['passed_checks']}/"
        f"{validation['total_checks']}",
        "",
        "| Check | Status |",
        "|---|---|"
    ])

    for name, passed in validation["checks"].items():

        lines.append(
            f"| {name} | "
            f"{'PASS' if passed else 'FAIL'} |"
        )

    lines.extend([
        "",
        "## 10. Source Reports",
        "",
        "| Phase | File | Status |",
        "|---|---|---|"
    ])

    for source in report["source_reports"].values():

        lines.append(
            f"| {source['phase']} | "
            f"{source['path']} | "
            f"{'PASS' if source['passed'] else 'FAIL'} |"
        )

    lines.extend([
        "",
        "## 11. Limitations",
        ""
    ])

    for limitation in report["limitations"]:

        lines.append(
            f"- {limitation}"
        )

    lines.extend([
        "",
        "## 12. Readiness",
        "",
        "Ready for plan validation: "
        f"{report['summary']['ready_for_plan_validation']}",
        "",
        "Rendering verified: False",
        ""
    ])

    return "\n".join(lines)


# ==========================================
# 16. MAIN REPORT GENERATOR
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 65)
    print("FINAL INTELLIGENT LAYOUT REPORT")
    print("=" * 65)

    offline_tests = run_offline_tests()

    if not all(offline_tests.values()):

        raise RuntimeError(
            "Offline validation failed."
        )

    reports = load_reports()

    geometry = extract_geometry_metrics(
        reports
    )

    camera = extract_camera_metrics(
        reports
    )

    context = extract_context_metrics(
        reports
    )

    selection = extract_selection_metrics(
        reports
    )

    sensitivity = extract_sensitivity_metrics(
        reports
    )

    robustness = extract_robustness_metrics(
        reports
    )

    comparison = build_aspect_ratio_comparison(
        reports
    )

    validation = validate_final_report(
        reports,
        geometry,
        selection,
        sensitivity,
        robustness
    )

    passed = validation["passed"]

    summary = {
        "source_reports":
            len(reports),

        "passed_source_reports":
            sum(
                item["passed"]
                for item in reports.values()
            ),

        "offline_tests":
            len(offline_tests),

        "passed_offline_tests":
            sum(offline_tests.values()),

        "cross_stage_checks":
            validation["total_checks"],

        "passed_cross_stage_checks":
            validation["passed_checks"],

        "trajectory_experiments":
            geometry["trajectory_experiments"],

        "geometry_coverage_percent":
            geometry["geometry_coverage_percent"],

        "subject_preservation_percent":
            geometry["subject_preservation_percent"],

        "source_retention_percent":
            geometry["source_retention_percent"],

        "geometry_errors":
            geometry["geometry_errors"],

        "sensitivity_experiments":
            sensitivity["total_experiments"],

        "robustness_experiments":
            robustness["total_experiments"],

        "constraint_violations":
            sensitivity["constraint_violations"]
            + robustness["constraint_violations"],

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "rendering_verified": False,

        "final_intelligent_layout_report_passed":
            passed,

        "ready_for_plan_validation":
            passed,

        "processing_seconds":
            time.perf_counter() - start
    }

    report = {
        "schema_version": "1.0",

        "phase": "9.7.8.4",

        "generated_at":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "summary": summary,

        "geometry": geometry,

        "camera": camera,

        "context_and_effects": context,

        "layout_selection": selection,

        "sensitivity": sensitivity,

        "robustness": robustness,

        "aspect_ratio_comparison": comparison,

        "offline_tests": offline_tests,

        "validation": validation,

        "source_reports": {

            name: {
                key: value

                for key, value in item.items()

                if key != "report"
            }

            for name, item in reports.items()
        },

        "limitations": [
            "All metrics are derived from upstream reports.",

            "This module does not independently rerun "
            "computer vision or geometry experiments.",

            "Repeated experiments are not independent videos.",

            "Subject preservation is bounding-box based.",

            "Missing geometry frames are excluded "
            "from containment measurements.",

            "Source retention is not equivalent "
            "to semantic context preservation.",

            "Weight agreement does not establish accuracy.",

            "Noise experiments use cached scoring features.",

            "Scoring weights remain provisional.",

            "Perceptual quality has not been established.",

            "Actual video rendering is not verified.",

            "Readiness applies to plan validation, "
            "not production deployment."
        ]
    }

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    JSON_REPORT.write_text(
        json.dumps(
            report,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    MARKDOWN_REPORT.write_text(
        generate_markdown(report),
        encoding="utf-8"
    )

    print("\nCROSS-STAGE VALIDATION")

    for name, success in (
        validation["checks"].items()
    ):

        print(
            f"{name}: "
            f"{'PASS' if success else 'FAIL'}"
        )

    print("\nFINAL SUMMARY")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print(f"\nJSON report: {JSON_REPORT}")

    print(f"Markdown report: {MARKDOWN_REPORT}")

    if not passed:

        raise SystemExit(1)

    return report


if __name__ == "__main__":

    main()