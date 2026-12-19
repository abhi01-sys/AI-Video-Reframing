import json
import math
import time

from pathlib import Path
from collections import Counter, defaultdict

from .background_blur_planner import validate_blur_plan

from .context_aware_layout_selector import (
    calculate_layout_score,
    validate_frame_geometry
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

OUTPUT = Path("output")

REPORT_PATH = OUTPUT / "context_effects_evaluation.json"

REPORTS = {
    "camera": (
        "final_camera_trajectories.json",
        "9.7.6.4",
        None
    ),

    "context": (
        "context_preservation_test.json",
        "9.7.7.1",
        "context_preservation_analysis_passed"
    ),

    "blur": (
        "background_blur_test.json",
        "9.7.7.2",
        "background_blur_planning_passed"
    ),

    "segmentation": (
        "segmentation_effects_test.json",
        "9.7.7.3",
        "segmentation_effects_planning_passed"
    ),

    "selection": (
        "context_aware_layout_test.json",
        "9.7.7.4",
        "context_aware_selection_passed"
    )
}

EFFECTS = ("none", "blur", "remove")

SCENARIOS = {
    "balanced": ("none", False),
    "preserve_context": ("none", True),
    "selective_blur": ("blur", False),
    "background_removal": ("remove", False)
}

EPSILON = 1e-8


# ==========================================
# 2. GENERAL UTILITIES
# ==========================================

def percentage(numerator, denominator):

    if denominator == 0:
        return None

    return 100 * numerator / denominator


def close(a, b):

    if a is None or b is None:
        return a is None and b is None

    return math.isclose(
        a, b,
        rel_tol=EPSILON,
        abs_tol=EPSILON
    )


def experiment_key(result):

    return (
        result["scene_id"],
        result["aspect_ratio"],
        result["planning_mode"],
        tuple(result["selected_objects"])
    )


def group_key(result):

    return (
        result["scene_id"],
        result["aspect_ratio"],
        tuple(result["selected_objects"])
    )


def index_results(results, include_effect=False):

    indexed = {}

    for result in results:

        key = experiment_key(result)

        if include_effect:
            key += (result["requested_effect"],)

        if key in indexed:
            raise ValueError(
                f"Duplicate experiment: {key}"
            )

        indexed[key] = result

    return indexed


# ==========================================
# 3. VALIDATION AUDITOR
# ==========================================

class Auditor:

    def __init__(self):

        self.total_checks = 0
        self.passed_checks = 0
        self.errors = []

        self.sections = defaultdict(
            lambda: {
                "total_checks": 0,
                "passed_checks": 0
            }
        )


    def check(
        self,
        condition,
        section,
        name,
        reference=None
    ):

        self.total_checks += 1

        self.sections[section][
            "total_checks"
        ] += 1

        if condition:

            self.passed_checks += 1

            self.sections[section][
                "passed_checks"
            ] += 1

        else:

            self.errors.append({
                "section": section,
                "check": name,
                "reference": reference
            })


    def summary(self):

        return {
            "total_checks": self.total_checks,

            "passed_checks": self.passed_checks,

            "failed_checks": len(self.errors),

            "pass_rate_percent": percentage(
                self.passed_checks,
                self.total_checks
            ),

            "passed": (
                self.total_checks > 0
                and not self.errors
            ),

            "sections": dict(self.sections),

            "errors": self.errors
        }


# ==========================================
# 4. LOAD UPSTREAM REPORTS
# ==========================================

def load_reports():

    reports = {}

    for name, config in REPORTS.items():

        filename, phase, success_key = config

        path = OUTPUT / filename

        if not path.exists():

            raise FileNotFoundError(
                f"Missing upstream report: {path}"
            )

        report = json.loads(
            path.read_text(
                encoding="utf-8-sig"
            )
        )

        if report["phase"] != phase:

            raise ValueError(
                f"Incorrect phase in {filename}"
            )

        if success_key is not None:

            if report["summary"][success_key] is not True:

                raise ValueError(
                    f"Upstream benchmark failed: {name}"
                )

        reports[name] = report

        print(f"Loaded: {filename}")

    return reports


# ==========================================
# 5. CONTEXT PRESERVATION AUDIT
# ==========================================

def audit_context(
    trajectory,
    context,
    auditor
):

    section = "context_preservation"

    key = experiment_key(trajectory)

    auditor.check(
        context["passed"],
        section,
        "upstream_context_passed",
        key
    )

    auditor.check(
        len(trajectory["frames"])
        == len(context["frames"]),
        section,
        "frame_count_consistency",
        key
    )

    selected = set(
        trajectory["selected_objects"]
    )

    for original, analyzed in zip(
        trajectory["frames"],
        context["frames"]
    ):

        ref = (key, original["frame_id"])

        auditor.check(
            original["frame_id"]
            == analyzed["frame_id"],
            section,
            "frame_identity",
            ref
        )

        auditor.check(
            original["layout"]
            == analyzed["layout"],
            section,
            "layout_identity",
            ref
        )

        retention = analyzed[
            "weighted_context_retention"
        ]

        if analyzed["context_status"] != "analyzed":

            auditor.check(
                retention is None,
                section,
                "missing_evidence_not_scored",
                ref
            )

            continue

        auditor.check(
            retention is not None
            and 0 <= retention <= 1,
            section,
            "valid_context_retention",
            ref
        )

        for obj in analyzed["context_objects"]:

            auditor.check(
                obj["object_id"] not in selected,
                section,
                "context_subject_separation",
                ref
            )

            auditor.check(
                0 <= obj["retention_ratio"] <= 1,
                section,
                "valid_object_retention",
                ref
            )

        if original["layout"] == "fit_with_blur":

            auditor.check(
                close(retention, 1.0),
                section,
                "full_source_context_retention",
                ref
            )


# ==========================================
# 6. BACKGROUND BLUR AUDIT
# ==========================================

def audit_blur(
    trajectory,
    blur_result,
    auditor
):

    section = "background_blur"

    key = experiment_key(trajectory)

    auditor.check(
        blur_result["passed"],
        section,
        "upstream_blur_passed",
        key
    )

    auditor.check(
        len(trajectory["frames"])
        == len(blur_result["frames"]),
        section,
        "frame_count_consistency",
        key
    )

    for original, planned in zip(
        trajectory["frames"],
        blur_result["frames"]
    ):

        ref = (key, original["frame_id"])

        auditor.check(
            original["frame_id"]
            == planned["frame_id"],
            section,
            "frame_identity",
            ref
        )

        auditor.check(
            original["layout"]
            == planned["layout"],
            section,
            "layout_identity",
            ref
        )

        plan = planned["effect_plan"]

        if original["layout"] == "fit_with_blur":

            auditor.check(
                plan is not None,
                section,
                "required_fallback_plan_available",
                ref
            )

            if plan is not None:

                validation = validate_blur_plan(
                    plan
                )

                auditor.check(
                    validation["passed"],
                    section,
                    "blur_geometry_valid",
                    ref
                )

                auditor.check(
                    plan["source_resolution"] == [
                        trajectory["source_width"],
                        trajectory["source_height"]
                    ],
                    section,
                    "source_resolution_consistency",
                    ref
                )

                auditor.check(
                    plan["aspect_ratio"]
                    == trajectory["aspect_ratio"],
                    section,
                    "aspect_ratio_consistency",
                    ref
                )

        else:

            auditor.check(
                plan is None,
                section,
                "no_unrequested_fallback",
                ref
            )


# ==========================================
# 7. SEGMENTATION EFFECTS AUDIT
# ==========================================

def audit_segmentation(
    trajectory,
    blur_result,
    effect_result,
    auditor
):

    section = "segmentation_effects"

    requested = effect_result[
        "requested_effect"
    ]

    key = experiment_key(trajectory)

    auditor.check(
        effect_result["passed"],
        section,
        "upstream_effect_passed",
        key
    )

    auditor.check(
        len(trajectory["frames"])
        == len(effect_result["frames"])
        == len(blur_result["frames"]),
        section,
        "frame_count_consistency",
        key
    )

    for original, blur, planned in zip(
        trajectory["frames"],
        blur_result["frames"],
        effect_result["frames"]
    ):

        ref = (
            key,
            original["frame_id"],
            requested
        )

        auditor.check(
            original["frame_id"]
            == planned["frame_id"]
            == blur["frame_id"],
            section,
            "frame_identity",
            ref
        )

        auditor.check(
            original["layout"]
            == planned["layout"]
            == blur["layout"],
            section,
            "layout_identity",
            ref
        )

        auditor.check(
            planned["selected_objects"]
            == original["selected_objects"],
            section,
            "selected_subject_identity",
            ref
        )

        auditor.check(
            planned["requested_effect"]
            == requested,
            section,
            "requested_effect_identity",
            ref
        )

        auditor.check(
            planned["existing_layout_effect"]
            == blur["effect_plan"],
            section,
            "existing_effect_consistency",
            ref
        )

        evidence = planned["mask_evidence"]

        selected = set(
            original["selected_objects"]
        )

        available = set(
            evidence["available_objects"]
        )

        missing = set(
            evidence["missing_objects"]
        )

        auditor.check(
            available.union(missing) == selected
            and not available.intersection(missing),
            section,
            "mask_evidence_partition",
            ref
        )

        complete = bool(selected) and not missing

        auditor.check(
            evidence["all_masks_available"]
            == complete,
            section,
            "complete_mask_flag_consistency",
            ref
        )

        if original["layout"] == "none":

            expected_status = "missing_geometry"

        elif requested == "none":

            expected_status = "not_requested"

        elif not complete:

            expected_status = (
                "insufficient_mask_evidence"
            )

        elif (
            requested == "remove"
            and original["layout"] == "fit_with_blur"
        ):

            expected_status = "layout_effect_conflict"

        else:

            expected_status = "conditionally_planned"

        auditor.check(
            planned["effect_status"]
            == expected_status,
            section,
            "correct_effect_decision",
            ref
        )

        plan = planned["segmentation_effect_plan"]

        auditor.check(
            (plan is not None)
            == (
                expected_status
                == "conditionally_planned"
            ),
            section,
            "effect_plan_consistency",
            ref
        )

        if plan is None:
            continue

        references = plan["mask_references"]

        auditor.check(
            Counter(
                item["object_id"]
                for item in references
            )
            == Counter(original["selected_objects"]),
            section,
            "all_subject_masks_present",
            ref
        )

        auditor.check(
            all(
                item["scene_id"]
                == trajectory["scene_id"]

                and item["frame_id"]
                == original["frame_id"]

                and item["metadata_available"]

                for item in references
            ),
            section,
            "mask_reference_identity",
            ref
        )

        auditor.check(
            plan["execution_ready"] is False
            and plan["mask_files_verified"] is False
            and plan["rendering_verified"] is False,
            section,
            "no_unverified_execution_claim",
            ref
        )


# ==========================================
# 8. LAYOUT SELECTION AUDIT
# ==========================================

def audit_selection(
    decision,
    expected_modes,
    auditor
):

    section = "layout_selection"

    key = (
        group_key(decision),
        decision["scenario"]
    )

    expected_effect, expected_context = SCENARIOS[
        decision["scenario"]
    ]

    auditor.check(
        decision["requested_effect"]
        == expected_effect

        and decision["preserve_context"]
        == expected_context,
        section,
        "scenario_consistency",
        key
    )

    ranked = decision["ranked_candidates"]

    rejected = decision["rejected_candidates"]

    candidates = ranked + rejected

    auditor.check(
        len(candidates)
        == decision["candidate_count"],
        section,
        "candidate_count_consistency",
        key
    )

    auditor.check(
        Counter(
            candidate["planning_mode"]
            for candidate in candidates
        )
        == Counter(expected_modes),
        section,
        "candidate_strategy_identity",
        key
    )

    for candidate in candidates:

        auditor.check(
            group_key(candidate)
            == group_key(decision),
            section,
            "candidate_group_identity",
            key
        )

    auditor.check(
        all(c["eligible"] for c in ranked)
        and all(not c["eligible"] for c in rejected),
        section,
        "candidate_eligibility_partition",
        key
    )

    for candidate in ranked:

        recalculated = calculate_layout_score(
            candidate["features"]
        )

        auditor.check(
            close(
                recalculated["layout_score"],
                candidate["layout_score"]
            ),
            section,
            "utility_score_consistency",
            key
        )

        auditor.check(
            candidate["geometry_valid"],
            section,
            "eligible_geometry_valid",
            key
        )

        if expected_context:

            auditor.check(
                candidate["full_source_preserved"],
                section,
                "context_requirement_satisfied",
                key
            )

        if expected_effect != "none":

            auditor.check(
                close(
                    candidate["features"][
                        "effect_support"
                    ],
                    1.0
                ),
                section,
                "complete_effect_support",
                key
            )

    if decision["selection_status"] == "selected":

        auditor.check(
            bool(ranked),
            section,
            "selected_candidate_exists",
            key
        )

        if not ranked:
            return

        expected = sorted(
            ranked,

            key=lambda c: (
                -c["layout_score"],
                -c["geometry_coverage_percent"],
                c["visible_layout_switches"],
                c["planning_mode"]
            )
        )[0]

        auditor.check(
            decision["selected_strategy"]
            == expected["planning_mode"],
            section,
            "optimal_strategy_selected",
            key
        )

        auditor.check(
            close(
                decision["selected_score"],
                expected["layout_score"]
            ),
            section,
            "selected_score_consistency",
            key
        )

        auditor.check(
            decision["selected_candidate"]
            == expected,
            section,
            "selected_candidate_consistency",
            key
        )

    else:

        auditor.check(
            decision["selection_status"]
            == "insufficient_evidence"

            and not ranked

            and decision["selected_strategy"]
            is None,
            section,
            "valid_abstention",
            key
        )


# ==========================================
# 9. PERFORMANCE METRICS
# ==========================================

def collect_metrics(reports):

    context = reports["context"]["summary"]

    blur = reports["blur"]["summary"]

    segmentation = reports["segmentation"]

    selection = reports["selection"]

    effect_metrics = {}

    for effect, result in (
        segmentation["effect_summaries"].items()
    ):

        effect_metrics[effect] = {
            "experiments": result["experiments"],

            "valid_geometry_frames":
                result["valid_geometry_frames"],

            "mask_evidence_coverage_percent":
                result["mask_evidence_coverage_percent"],

            "conditionally_planned_frames":
                result["conditionally_planned_frames"],

            "effect_feasibility_percent": (
                percentage(
                    result["conditionally_planned_frames"],
                    result["valid_geometry_frames"]
                )

                if effect != "none"

                else None
            ),

            "insufficient_mask_frames":
                result["insufficient_mask_frames"],

            "layout_conflict_frames":
                result["layout_conflict_frames"]
        }

    scenario_metrics = {}

    for scenario, result in (
        selection["scenario_summaries"].items()
    ):

        scenario_metrics[scenario] = {
            **result,

            "selection_rate_percent": percentage(
                result["successful_selections"],
                result["experiments"]
            ),

            "abstention_rate_percent": percentage(
                result["abstentions"],
                result["experiments"]
            )
        }

    return {
        "context_preservation": {
            "weighted_retention_percent":
                context[
                    "weighted_context_retention_percent"
                ],

            "weighted_loss_percent":
                context[
                    "weighted_context_loss_percent"
                ],

            "evidence_coverage_percent":
                context[
                    "context_evidence_coverage_percent"
                ],

            "high_importance_loss_frames":
                context[
                    "high_importance_loss_frames"
                ]
        },

        "background_blur": {
            "fallback_frames":
                blur["fallback_frames"],

            "blur_planned_frames":
                blur["blur_planned_frames"],

            "blur_usage_percent":
                blur["blur_usage_percent"],

            "cached_geometry_plans":
                blur["unique_cached_blur_plans"]
        },

        "segmentation_effects":
            effect_metrics,

        "layout_selection":
            scenario_metrics,

        "aspect_ratio_context_comparison":
            reports["context"][
                "aspect_ratio_summaries"
            ],

        "aspect_ratio_blur_comparison":
            reports["blur"][
                "aspect_ratio_summaries"
            ]
    }


# ==========================================
# 10. UPSTREAM PERFORMANCE AGGREGATION
# ==========================================

def aggregate_upstream_reports(reports):

    summaries = {}

    total_offline_tests = 0
    passed_offline_tests = 0

    total_reported_seconds = 0.0

    for name in (
        "context",
        "blur",
        "segmentation",
        "selection"
    ):

        summary = reports[name]["summary"]

        total_offline_tests += summary[
            "offline_tests"
        ]

        passed_offline_tests += summary[
            "passed_offline_tests"
        ]

        duration = summary[
            "total_benchmark_seconds"
        ]

        total_reported_seconds += duration

        summaries[name] = {
            "offline_tests":
                summary["offline_tests"],

            "passed_offline_tests":
                summary["passed_offline_tests"],

            "reported_processing_seconds":
                duration,

            "new_llm_calls":
                summary["new_llm_calls"],

            "new_vision_inference_calls":
                summary["new_vision_inference_calls"]
        }

    return {
        "module_summaries": summaries,

        "total_reported_offline_tests":
            total_offline_tests,

        "passed_reported_offline_tests":
            passed_offline_tests,

        "total_reported_benchmark_seconds":
            total_reported_seconds,

        "total_reported_llm_calls": sum(
            s["new_llm_calls"]
            for s in summaries.values()
        ),

        "total_reported_vision_calls": sum(
            s["new_vision_inference_calls"]
            for s in summaries.values()
        )
    }


# ==========================================
# 11. OFFLINE TESTS
# ==========================================

def run_offline_tests():

    tests = {
        "percentage_full":
            percentage(10, 10) == 100,

        "percentage_half":
            percentage(5, 10) == 50,

        "percentage_zero":
            percentage(0, 10) == 0,

        "undefined_percentage":
            percentage(0, 0) is None,

        "floating_point_comparison":
            close(0.1 + 0.2, 0.3),

        "missing_value_comparison":
            close(None, None),

        "missing_vs_zero":
            not close(None, 0),

        "different_values":
            not close(0.5, 0.8)
    }

    auditor = Auditor()

    auditor.check(
        True, "test", "valid"
    )

    auditor.check(
        False, "test", "invalid"
    )

    summary = auditor.summary()

    tests["auditor_check_count"] = (
        summary["total_checks"] == 2
    )

    tests["auditor_pass_count"] = (
        summary["passed_checks"] == 1
    )

    tests["auditor_error_count"] = (
        summary["failed_checks"] == 1
    )

    tests["auditor_failure_detection"] = (
        summary["passed"] is False
    )

    tests["empty_audit_not_passed"] = (
        Auditor().summary()["passed"] is False
    )

    example = {
        "scene_id": 1,
        "aspect_ratio": "9:16",
        "planning_mode": "single_subject",
        "selected_objects": ["S1_ID1"]
    }

    tests["experiment_identity"] = (
        experiment_key(example)
        == (
            1,
            "9:16",
            "single_subject",
            ("S1_ID1",)
        )
    )

    tests["group_identity"] = (
        group_key(example)
        == (
            1,
            "9:16",
            ("S1_ID1",)
        )
    )

    try:

        index_results([example, example])

        tests["duplicate_experiment_rejected"] = False

    except ValueError:

        tests["duplicate_experiment_rejected"] = True

    for name, passed in tests.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    return tests


# ==========================================
# 12. MAIN EVALUATION
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 65)
    print("CONTEXT AND EFFECTS EVALUATION")
    print("=" * 65)

    offline_tests = run_offline_tests()

    if not all(offline_tests.values()):

        raise RuntimeError(
            "Evaluator offline tests failed."
        )

    reports = load_reports()

    trajectories = index_results(
        reports["camera"]["trajectories"]
    )

    contexts = index_results(
        reports["context"]["context_results"]
    )

    blur_results = index_results(
        reports["blur"]["blur_results"]
    )

    effects = index_results(
        reports["segmentation"][
            "segmentation_effect_results"
        ],
        include_effect=True
    )

    decisions = reports["selection"][
        "layout_decisions"
    ]

    if not trajectories or not decisions:

        raise ValueError(
            "Empty benchmark inputs."
        )

    if not (
        trajectories.keys()
        == contexts.keys()
        == blur_results.keys()
    ):

        raise ValueError(
            "Upstream experiment mismatch."
        )

    expected_effect_keys = {
        key + (effect,)

        for key in trajectories

        for effect in EFFECTS
    }

    if effects.keys() != expected_effect_keys:

        raise ValueError(
            "Segmentation experiment mismatch."
        )

    groups = defaultdict(list)

    for trajectory in trajectories.values():

        groups[group_key(trajectory)].append(
            trajectory["planning_mode"]
        )

    expected_decisions = {
        (key, scenario)

        for key in groups

        for scenario in SCENARIOS
    }

    actual_decisions = [
        (
            group_key(decision),
            decision["scenario"]
        )

        for decision in decisions
    ]

    if (
        set(actual_decisions) != expected_decisions

        or len(actual_decisions)
        != len(expected_decisions)
    ):

        raise ValueError(
            "Missing or duplicate layout decisions."
        )

    auditor = Auditor()

    # --------------------------------------
    # Audit every source trajectory.
    # --------------------------------------

    for key, trajectory in trajectories.items():

        auditor.check(
            trajectory["passed"],
            "camera_geometry",
            "upstream_trajectory_passed",
            key
        )

        for frame in trajectory["frames"]:

            validation = validate_frame_geometry(
                frame,
                trajectory["source_width"],
                trajectory["source_height"]
            )

            auditor.check(
                validation["valid"],
                "camera_geometry",
                "subject_geometry_valid",
                (key, frame["frame_id"])
            )

        audit_context(
            trajectory,
            contexts[key],
            auditor
        )

        audit_blur(
            trajectory,
            blur_results[key],
            auditor
        )

        for effect in EFFECTS:

            audit_segmentation(
                trajectory,
                blur_results[key],
                effects[key + (effect,)],
                auditor
            )

        print(
            f"Audited scene {key[0]} | "
            f"{key[1]} | {key[2]}"
        )

    # --------------------------------------
    # Audit layout decisions.
    # --------------------------------------

    for decision in decisions:

        modes = groups[group_key(decision)]

        audit_selection(
            decision,
            modes + ["full_source"],
            auditor
        )

    upstream = aggregate_upstream_reports(
        reports
    )

    auditor.check(
        upstream["total_reported_offline_tests"]
        == upstream["passed_reported_offline_tests"],
        "upstream_consistency",
        "all_reported_offline_tests_passed"
    )

    auditor.check(
        upstream["total_reported_llm_calls"] == 0,
        "upstream_consistency",
        "no_additional_llm_calls"
    )

    auditor.check(
        upstream["total_reported_vision_calls"] == 0,
        "upstream_consistency",
        "no_additional_vision_calls"
    )

    validation = auditor.summary()

    metrics = collect_metrics(reports)

    passed = validation["passed"]

    summary = {
        "offline_tests":
            len(offline_tests),

        "passed_offline_tests":
            sum(offline_tests.values()),

        "source_reports":
            len(reports),

        "source_trajectories":
            len(trajectories),

        "source_frame_instances": sum(
            len(t["frames"])
            for t in trajectories.values()
        ),

        "segmentation_experiments":
            len(effects),

        "layout_selection_experiments":
            len(decisions),

        "total_validation_checks":
            validation["total_checks"],

        "passed_validation_checks":
            validation["passed_checks"],

        "failed_validation_checks":
            validation["failed_checks"],

        "validation_pass_rate_percent":
            validation["pass_rate_percent"],

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "mask_files_verified": False,

        "rendering_verified": False,

        "context_effects_evaluation_passed":
            passed,

        "ready_for_layout_benchmarking":
            passed,

        "processing_seconds":
            time.perf_counter() - start
    }

    report = {
        "schema_version": "1.0",

        "phase": "9.7.7.5",

        "summary": summary,

        "offline_tests": offline_tests,

        "upstream_performance": upstream,

        "performance_metrics": metrics,

        "validation": validation,

        "limitations": [
            "Validation measures planning consistency.",

            "Actual mask files are not verified.",

            "Context retention is bounding-box based.",

            "Effect feasibility is metadata based.",

            "Layout utility uses heuristic weights.",

            "Selection auditing checks reported candidate "
            "features and ranking, not independent "
            "reconstruction of every candidate.",

            "Upstream benchmark durations are reported "
            "values, not newly measured inference times.",

            "Frame instances repeat across configurations.",

            "No perceptual quality evaluation is performed.",

            "Actual video rendering remains unverified."
        ]
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.write_text(
        json.dumps(
            report,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 65)

    print(json.dumps(summary, indent=4))

    print("\nCONTEXT METRICS")

    print(json.dumps(
        metrics["context_preservation"],
        indent=4
    ))

    print("\nBACKGROUND BLUR METRICS")

    print(json.dumps(
        metrics["background_blur"],
        indent=4
    ))

    print("\nSEGMENTATION EFFECT METRICS")

    print(json.dumps(
        metrics["segmentation_effects"],
        indent=4
    ))

    print("\nLAYOUT SELECTION METRICS")

    print(json.dumps(
        metrics["layout_selection"],
        indent=4
    ))

    if validation["errors"]:

        print("\nFIRST 10 VALIDATION ERRORS")

        print(json.dumps(
            validation["errors"][:10],
            indent=4
        ))

    print(f"\nReport saved: {REPORT_PATH}")

    if not passed:

        raise SystemExit(1)

    return report


if __name__ == "__main__":

    main()