import json
import math
import time

from pathlib import Path
from itertools import product
from collections import Counter, defaultdict
from statistics import mean


# ==========================================
# 1. CONFIGURATION
# ==========================================

OUTPUT = Path("output")

INPUT_PATH = (
    OUTPUT / "context_aware_layout_test.json"
)

EVALUATION_PATH = (
    OUTPUT / "comprehensive_layout_evaluation.json"
)

REPORT_PATH = (
    OUTPUT / "layout_weight_sensitivity.json"
)

FEATURES = (
    "context_retention",
    "subject_prominence",
    "layout_stability",
    "effect_support"
)

BASELINE_WEIGHTS = {
    "context_retention": 0.35,
    "subject_prominence": 0.30,
    "layout_stability": 0.20,
    "effect_support": 0.15
}

MANUAL_PROFILES = {
    "baseline": (0.35, 0.30, 0.20, 0.15),
    "equal_weights": (0.25, 0.25, 0.25, 0.25),
    "context_focused": (0.60, 0.15, 0.15, 0.10),
    "subject_focused": (0.15, 0.60, 0.15, 0.10),
    "stability_focused": (0.15, 0.15, 0.60, 0.10),
    "effect_focused": (0.15, 0.15, 0.10, 0.60)
}

EPSILON = 1e-8

LOW_MARGIN_THRESHOLD = 0.03


# ==========================================
# 2. GENERAL UTILITIES
# ==========================================

def load_json(path):

    if not path.exists():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def percentage(numerator, denominator):

    if denominator == 0:
        return None

    return 100 * numerator / denominator


def decision_key(decision):

    return (
        decision["scene_id"],
        decision["aspect_ratio"],
        tuple(decision["selected_objects"]),
        decision["scenario"]
    )


def validate_weights(weights):

    if set(weights) != set(FEATURES):

        raise ValueError(
            "Incorrect feature weights."
        )

    for value in weights.values():

        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or value <= 0
            or value > 1
        ):

            raise ValueError(
                f"Invalid weight: {value}"
            )

    if not math.isclose(
        sum(weights.values()),
        1.0,
        abs_tol=EPSILON
    ):

        raise ValueError(
            "Weights must sum to 1."
        )

    return True


# ==========================================
# 3. GENERATE WEIGHT CONFIGURATIONS
# ==========================================

def generate_configurations():

    configurations = []

    # Manually designed profiles.
    for name, values in MANUAL_PROFILES.items():

        weights = dict(
            zip(FEATURES, values)
        )

        validate_weights(weights)

        configurations.append({
            "configuration_id": name,
            "configuration_type": "manual",
            "weights": weights
        })

    # Integer grid avoids floating-point
    # errors during combination generation.
    for values in product(
        range(1, 8),
        repeat=4
    ):

        if sum(values) != 10:
            continue

        weights = {
            feature: value / 10

            for feature, value in zip(
                FEATURES,
                values
            )
        }

        validate_weights(weights)

        name = "grid_" + "_".join(
            str(value)
            for value in values
        )

        configurations.append({
            "configuration_id": name,
            "configuration_type": "grid",
            "weights": weights
        })

    return configurations


# ==========================================
# 4. WEIGHTED LAYOUT SCORING
# ==========================================

def calculate_score(features, weights):

    validate_weights(weights)

    available = {}

    for feature in FEATURES:

        value = features.get(feature)

        # Missing evidence is not zero.
        if value is None:
            continue

        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):

            raise ValueError(
                f"Invalid feature: {feature}={value}"
            )

        available[feature] = value

    if not available:

        return {
            "layout_score": None,
            "effective_weights": {},
            "contributions": {},
            "available_features": []
        }

    weight_sum = sum(
        weights[feature]
        for feature in available
    )

    effective_weights = {
        feature: weights[feature] / weight_sum

        for feature in available
    }

    contributions = {
        feature: (
            available[feature]
            * effective_weights[feature]
        )

        for feature in available
    }

    score = sum(contributions.values())

    return {
        "layout_score": score,
        "effective_weights": effective_weights,
        "contributions": contributions,
        "available_features": list(available)
    }


# ==========================================
# 5. HARD CONSTRAINT VALIDATION
# ==========================================

def validate_candidate(candidate, decision):

    if candidate["eligible"] is not True:
        return False

    if candidate["geometry_valid"] is not True:
        return False

    if candidate["scene_id"] != decision["scene_id"]:
        return False

    if candidate["aspect_ratio"] != decision["aspect_ratio"]:
        return False

    if (
        candidate["selected_objects"]
        != decision["selected_objects"]
    ):
        return False

    if (
        candidate["requested_effect"]
        != decision["requested_effect"]
    ):
        return False

    if (
        candidate["preserve_context"]
        != decision["preserve_context"]
    ):
        return False

    # Explicit context requirement.
    if decision["preserve_context"]:

        if candidate["full_source_preserved"] is not True:
            return False

    # Requested effects require complete support.
    if decision["requested_effect"] != "none":

        effect_support = candidate[
            "features"
        ].get("effect_support")

        if effect_support is None:
            return False

        if not math.isclose(
            effect_support,
            1.0,
            abs_tol=EPSILON
        ):
            return False

    return True


# ==========================================
# 6. RERANK LAYOUT CANDIDATES
# ==========================================

def rerank_decision(decision, weights):

    ranked = []

    # Only previously eligible candidates
    # can participate in weight sensitivity.
    for candidate in decision["ranked_candidates"]:

        if not validate_candidate(
            candidate,
            decision
        ):

            raise ValueError(
                "Invalid eligible candidate: "
                f"{decision_key(decision)}"
            )

        details = calculate_score(
            candidate["features"],
            weights
        )

        score = details["layout_score"]

        if score is None:
            continue

        ranked.append({
            "planning_mode":
                candidate["planning_mode"],

            "layout_score": score,

            "geometry_coverage_percent":
                candidate["geometry_coverage_percent"],

            "visible_layout_switches":
                candidate["visible_layout_switches"],

            "features":
                candidate["features"],

            "effective_weights":
                details["effective_weights"],

            "contributions":
                details["contributions"]
        })

    # Preserve the original selector's
    # deterministic tie-breaking policy.
    ranked.sort(
        key=lambda candidate: (
            -candidate["layout_score"],
            -candidate["geometry_coverage_percent"],
            candidate["visible_layout_switches"],
            candidate["planning_mode"]
        )
    )

    result = {
        "scene_id": decision["scene_id"],

        "aspect_ratio": decision["aspect_ratio"],

        "selected_objects": decision["selected_objects"],

        "scenario": decision["scenario"],

        "requested_effect": decision["requested_effect"],

        "preserve_context": decision["preserve_context"],

        "eligible_candidate_count": len(ranked),

        "rejected_candidate_count": len(
            decision["rejected_candidates"]
        ),

        "selection_status": "insufficient_evidence",

        "selected_strategy": None,

        "selected_score": None,

        "score_margin": None,

        "low_margin": False,

        "ranked_candidates": ranked,

        "execution_verified": False
    }

    if not ranked:
        return result

    winner = ranked[0]

    result["selection_status"] = "selected"

    result["selected_strategy"] = (
        winner["planning_mode"]
    )

    result["selected_score"] = (
        winner["layout_score"]
    )

    if len(ranked) > 1:

        margin = (
            ranked[0]["layout_score"]
            - ranked[1]["layout_score"]
        )

        result["score_margin"] = margin

        result["low_margin"] = (
            margin < LOW_MARGIN_THRESHOLD
        )

    return result


# ==========================================
# 7. BASELINE REPRODUCTION
# ==========================================

def reproduce_baseline(decisions):

    checks = 0
    errors = []

    for decision in decisions:

        reproduced = rerank_decision(
            decision,
            BASELINE_WEIGHTS
        )

        key = decision_key(decision)

        conditions = {
            "selection_status": (
                reproduced["selection_status"]
                == decision["selection_status"]
            ),

            "selected_strategy": (
                reproduced["selected_strategy"]
                == decision["selected_strategy"]
            ),

            "eligible_candidate_count": (
                reproduced["eligible_candidate_count"]
                == len(decision["ranked_candidates"])
            )
        }

        if decision["selected_score"] is None:

            conditions["selected_score"] = (
                reproduced["selected_score"] is None
            )

        else:

            conditions["selected_score"] = (
                reproduced["selected_score"] is not None

                and math.isclose(
                    reproduced["selected_score"],
                    decision["selected_score"],
                    abs_tol=EPSILON
                )
            )

        original_candidates = {
            candidate["planning_mode"]: candidate

            for candidate in
            decision["ranked_candidates"]
        }

        for candidate in reproduced["ranked_candidates"]:

            original = original_candidates[
                candidate["planning_mode"]
            ]

            conditions[
                f"score_{candidate['planning_mode']}"
            ] = math.isclose(
                candidate["layout_score"],
                original["layout_score"],
                abs_tol=EPSILON
            )

        for name, passed in conditions.items():

            checks += 1

            if not passed:

                errors.append({
                    "decision": key,
                    "check": name
                })

    return {
        "decisions": len(decisions),
        "total_checks": checks,
        "passed_checks": checks - len(errors),
        "errors": errors,
        "passed": not errors
    }


# ==========================================
# 8. CONFIGURATION-LEVEL METRICS
# ==========================================

def summarize_configuration(results):

    selected = [
        result

        for result in results

        if result["selection_status"] == "selected"
    ]

    changed = sum(
        result["strategy_changed"]
        for result in results
    )

    competitive = [
        result

        for result in results

        if result["eligible_candidate_count"] > 1
    ]

    competitive_changes = sum(
        result["strategy_changed"]
        for result in competitive
    )

    margins = [
        result["score_margin"]

        for result in results

        if result["score_margin"] is not None
    ]

    return {
        "experiments": len(results),

        "successful_selections": len(selected),

        "abstentions": len(results) - len(selected),

        "strategy_changes": changed,

        "decision_agreement_percent": percentage(
            len(results) - changed,
            len(results)
        ),

        "selected_decision_agreement_percent":
            percentage(
                len(selected) - sum(
                    r["strategy_changed"]
                    for r in selected
                ),
                len(selected)
            ),

        "competitive_decisions": len(competitive),

        "competitive_strategy_changes":
            competitive_changes,

        "competitive_agreement_percent":
            percentage(
                len(competitive) - competitive_changes,
                len(competitive)
            ),

        "low_margin_decisions": sum(
            result["low_margin"]
            for result in results
        ),

        "mean_score_margin": (
            mean(margins)
            if margins else None
        ),

        "minimum_score_margin": (
            min(margins)
            if margins else None
        ),

        "mean_selected_score": (
            mean([
                result["selected_score"]
                for result in selected
            ])

            if selected else None
        ),

        "strategy_distribution": dict(
            Counter(
                result["selected_strategy"]
                for result in selected
            )
        ),

        "constraint_violations": sum(
            not result["constraints_preserved"]
            for result in results
        )
    }


# ==========================================
# 9. EVALUATE ONE CONFIGURATION
# ==========================================

def evaluate_configuration(
    configuration,
    decisions
):

    start = time.perf_counter()

    results = []

    for decision in decisions:

        result = rerank_decision(
            decision,
            configuration["weights"]
        )

        result["baseline_strategy"] = (
            decision["selected_strategy"]
        )

        result["strategy_changed"] = (
            result["selected_strategy"]
            != decision["selected_strategy"]
        )

        eligible_modes = {
            candidate["planning_mode"]

            for candidate in
            decision["ranked_candidates"]
        }

        result["constraints_preserved"] = (
            result["selection_status"]
            == decision["selection_status"]

            and (
                result["selected_strategy"] is None

                or result["selected_strategy"]
                in eligible_modes
            )

            and result["eligible_candidate_count"]
            == len(decision["ranked_candidates"])
        )

        results.append(result)

    summary = summarize_configuration(results)

    scenario_summaries = {}

    for scenario in sorted({
        result["scenario"]
        for result in results
    }):

        scenario_summaries[scenario] = (
            summarize_configuration([
                result

                for result in results

                if result["scenario"] == scenario
            ])
        )

    return {
        **configuration,

        "summary": summary,

        "scenario_summaries":
            scenario_summaries,

        "processing_seconds":
            time.perf_counter() - start,

        "results": results
    }


# ==========================================
# 10. DECISION-LEVEL SENSITIVITY
# ==========================================

def analyze_decision_sensitivity(
    configuration_results
):

    groups = defaultdict(list)

    # Use the systematic grid only.
    # Manual profiles are reported separately.
    for configuration in configuration_results:

        if configuration["configuration_type"] != "grid":
            continue

        for result in configuration["results"]:

            groups[decision_key(result)].append(
                result
            )

    sensitivity = []

    for key, results in groups.items():

        distribution = Counter(
            result["selected_strategy"]
            or "abstained"

            for result in results
        )

        changed = sum(
            result["strategy_changed"]
            for result in results
        )

        margins = [
            result["score_margin"]

            for result in results

            if result["score_margin"] is not None
        ]

        sensitivity.append({
            "scene_id": key[0],

            "aspect_ratio": key[1],

            "selected_objects": list(key[2]),

            "scenario": key[3],

            "configurations": len(results),

            "baseline_strategy":
                results[0]["baseline_strategy"],

            "eligible_candidate_count":
                results[0]["eligible_candidate_count"],

            "distinct_outcomes": len(distribution),

            "strategy_distribution":
                dict(distribution),

            "strategy_changes": changed,

            "baseline_agreement_percent":
                percentage(
                    len(results) - changed,
                    len(results)
                ),

            "weight_sensitive":
                len(distribution) > 1,

            "minimum_score_margin": (
                min(margins)
                if margins else None
            )
        })

    sensitivity.sort(
        key=lambda result: (
            -result["strategy_changes"],
            result["scene_id"],
            result["aspect_ratio"],
            result["scenario"]
        )
    )

    return sensitivity


# ==========================================
# 11. OFFLINE TESTS
# ==========================================

def run_offline_tests():

    configurations = generate_configurations()

    full = {
        feature: 1.0
        for feature in FEATURES
    }

    zero = {
        feature: 0.0
        for feature in FEATURES
    }

    missing = {
        feature: None
        for feature in FEATURES
    }

    partial = {
        "context_retention": None,
        "subject_prominence": 0.5,
        "layout_stability": 1.0,
        "effect_support": None
    }

    partial_result = calculate_score(
        partial,
        BASELINE_WEIGHTS
    )

    tests = {
        "configuration_count":
            len(configurations) == 90,

        "grid_configuration_count":
            sum(
                c["configuration_type"] == "grid"
                for c in configurations
            ) == 84,

        "manual_configuration_count":
            sum(
                c["configuration_type"] == "manual"
                for c in configurations
            ) == 6,

        "unique_configuration_ids":
            len({
                c["configuration_id"]
                for c in configurations
            }) == len(configurations),

        "maximum_score":
            math.isclose(
                calculate_score(
                    full,
                    BASELINE_WEIGHTS
                )["layout_score"],
                1.0
            ),

        "minimum_score":
            calculate_score(
                zero,
                BASELINE_WEIGHTS
            )["layout_score"] == 0.0,

        "missing_all_features":
            calculate_score(
                missing,
                BASELINE_WEIGHTS
            )["layout_score"] is None,

        "missing_feature_redistribution":
            math.isclose(
                partial_result["layout_score"],
                0.7
            ),

        "effective_weights_sum":
            math.isclose(
                sum(
                    partial_result[
                        "effective_weights"
                    ].values()
                ),
                1.0
            ),

        "missing_feature_not_zero":
            "context_retention" not in
            partial_result["effective_weights"]
    }

    for value in (
        -0.1,
        1.1,
        float("nan"),
        True
    ):

        try:

            calculate_score(
                {"context_retention": value},
                BASELINE_WEIGHTS
            )

            tests[f"invalid_feature_{value}"] = False

        except ValueError:

            tests[f"invalid_feature_{value}"] = True

    invalid_weights = {
        **BASELINE_WEIGHTS,
        "context_retention": 0.9
    }

    try:

        validate_weights(invalid_weights)

        tests["invalid_weight_sum"] = False

    except ValueError:

        tests["invalid_weight_sum"] = True

    empty_decision = {
        "scene_id": 1,
        "aspect_ratio": "9:16",
        "selected_objects": ["A"],
        "scenario": "balanced",
        "requested_effect": "none",
        "preserve_context": False,
        "ranked_candidates": [],
        "rejected_candidates": []
    }

    result = rerank_decision(
        empty_decision,
        BASELINE_WEIGHTS
    )

    tests["empty_candidate_abstention"] = (
        result["selection_status"]
        == "insufficient_evidence"

        and result["selected_strategy"] is None
    )

    for name, passed in tests.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    return tests


# ==========================================
# 12. MAIN BENCHMARK
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 65)
    print("LAYOUT WEIGHT SENSITIVITY BENCHMARK")
    print("=" * 65)

    offline_tests = run_offline_tests()

    if not all(offline_tests.values()):

        raise RuntimeError(
            "Offline tests failed."
        )

    source = load_json(INPUT_PATH)

    evaluation = load_json(EVALUATION_PATH)

    if source["phase"] != "9.7.7.4":

        raise ValueError(
            "Unexpected source report phase."
        )

    if evaluation["phase"] != "9.7.8.1":

        raise ValueError(
            "Unexpected evaluation report phase."
        )

    if not source["summary"][
        "context_aware_selection_passed"
    ]:

        raise ValueError(
            "Layout selection benchmark failed."
        )

    if not evaluation["summary"][
        "comprehensive_layout_evaluation_passed"
    ]:

        raise ValueError(
            "Comprehensive evaluation failed."
        )

    if source["configuration"]["weights"] != BASELINE_WEIGHTS:

        raise ValueError(
            "Source baseline weights do not match."
        )

    decisions = source["layout_decisions"]

    if not decisions:

        raise ValueError(
            "Empty layout decisions."
        )

    if len({
        decision_key(d)
        for d in decisions
    }) != len(decisions):

        raise ValueError(
            "Duplicate layout decisions."
        )

    # Verify the original scoring behavior.
    baseline_validation = reproduce_baseline(
        decisions
    )

    print("\nBASELINE REPRODUCTION")

    print(json.dumps(
        baseline_validation,
        indent=4
    ))

    if not baseline_validation["passed"]:

        raise RuntimeError(
            "Baseline reproduction failed."
        )

    configurations = generate_configurations()

    configuration_results = []

    for configuration in configurations:

        result = evaluate_configuration(
            configuration,
            decisions
        )

        configuration_results.append(result)

        summary = result["summary"]

        print(
            f"{result['configuration_id']} | "
            f"Agreement: "
            f"{summary['decision_agreement_percent']:.2f}% | "
            f"Changes: {summary['strategy_changes']} | "
            f"Violations: {summary['constraint_violations']}"
        )

    sensitivity = analyze_decision_sensitivity(
        configuration_results
    )

    grid_results = [
        result

        for result in configuration_results

        if result["configuration_type"] == "grid"
    ]

    manual_results = [
        result

        for result in configuration_results

        if result["configuration_type"] == "manual"
    ]

    all_experiments = sum(
        result["summary"]["experiments"]

        for result in configuration_results
    )

    violations = sum(
        result["summary"]["constraint_violations"]

        for result in configuration_results
    )

    baseline_selected = sum(
        decision["selection_status"] == "selected"

        for decision in decisions
    )

    baseline_abstentions = (
        len(decisions) - baseline_selected
    )

    competitive_count = sum(
        len(decision["ranked_candidates"]) > 1

        for decision in decisions
    )

    grid_agreements = [
        result["summary"][
            "decision_agreement_percent"
        ]

        for result in grid_results
    ]

    competitive_agreements = [
        result["summary"][
            "competitive_agreement_percent"
        ]

        for result in grid_results

        if result["summary"][
            "competitive_agreement_percent"
        ] is not None
    ]

    sensitive_decisions = [
        result

        for result in sensitivity

        if result["weight_sensitive"]
    ]

    # --------------------------------------
    # Cross-configuration validation
    # --------------------------------------

    checks = {
        "baseline_reproduced":
            baseline_validation["passed"],

        "expected_configuration_count":
            len(configuration_results) == 90,

        "expected_experiment_count":
            all_experiments == (
                len(configurations)
                * len(decisions)
            ),

        "source_decision_count_consistency":
            len(decisions)
            == source["summary"][
                "selection_experiments"
            ],

        "no_constraint_violations":
            violations == 0,

        "selection_count_preserved":
            all(
                result["summary"][
                    "successful_selections"
                ] == baseline_selected

                for result in configuration_results
            ),

        "abstention_count_preserved":
            all(
                result["summary"][
                    "abstentions"
                ] == baseline_abstentions

                for result in configuration_results
            ),

        "context_requirement_preserved":
            all(
                decision["selected_strategy"]
                in ("full_source", None)

                for configuration in configuration_results

                for decision in configuration["results"]

                if decision["preserve_context"]
            ),

        "baseline_identity":
            manual_results[0]["summary"][
                "strategy_changes"
            ] == 0,

        "decision_sensitivity_coverage":
            len(sensitivity) == len(decisions)
    }

    passed = all(checks.values())

    summary = {
        "offline_tests":
            len(offline_tests),

        "passed_offline_tests":
            sum(offline_tests.values()),

        "weight_configurations":
            len(configurations),

        "manual_configurations":
            len(manual_results),

        "grid_configurations":
            len(grid_results),

        "source_decisions":
            len(decisions),

        "total_experiments":
            all_experiments,

        "baseline_successful_selections":
            baseline_selected,

        "baseline_abstentions":
            baseline_abstentions,

        "competitive_decisions":
            competitive_count,

        "weight_sensitive_decisions":
            len(sensitive_decisions),

        "weight_invariant_decisions":
            len(decisions) - len(sensitive_decisions),

        "mean_grid_agreement_percent":
            mean(grid_agreements),

        "minimum_grid_agreement_percent":
            min(grid_agreements),

        "mean_competitive_agreement_percent": (
            mean(competitive_agreements)
            if competitive_agreements else None
        ),

        "minimum_competitive_agreement_percent": (
            min(competitive_agreements)
            if competitive_agreements else None
        ),

        "constraint_violations":
            violations,

        "cross_configuration_checks":
            len(checks),

        "passed_cross_configuration_checks":
            sum(checks.values()),

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "rendering_verified": False,

        "layout_weight_sensitivity_passed":
            passed,

        "ready_for_robustness_benchmarking":
            passed,

        "processing_seconds":
            time.perf_counter() - start
    }

    # Compact report: retain configuration summaries
    # rather than every repeated candidate record.
    compact_configurations = [
        {
            key: value

            for key, value in configuration.items()

            if key != "results"
        }

        for configuration in configuration_results
    ]

    report = {
        "schema_version": "1.0",

        "phase": "9.7.8.2",

        "summary": summary,

        "baseline_weights":
            BASELINE_WEIGHTS,

        "low_margin_threshold":
            LOW_MARGIN_THRESHOLD,

        "offline_tests":
            offline_tests,

        "baseline_validation":
            baseline_validation,

        "cross_configuration_checks":
            checks,

        "configuration_results":
            compact_configurations,

        "decision_sensitivity":
            sensitivity,

        "selected_configuration": {
            "configuration_id": "baseline",

            "weights": BASELINE_WEIGHTS,

            "reason": (
                "Retain the existing provisional weights. "
                "Sensitivity alone cannot establish "
                "perceptually optimal weights."
            )
        },

        "limitations": [
            "Uses cached candidate features.",

            "Candidate eligibility remains fixed.",

            "Grid search uses strictly positive weights.",

            "Grid agreement is not prediction accuracy.",

            "Invariant decisions may have only one "
            "eligible candidate or no candidates.",

            "Low-margin threshold is heuristic.",

            "Scores under different utility functions "
            "are not directly comparable as quality.",

            "Experiments reuse scenes from one video.",

            "No perceptual ground truth is available.",

            "No actual rendering is performed."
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
    print("FINAL SENSITIVITY SUMMARY")
    print("=" * 65)

    print(json.dumps(summary, indent=4))

    print("\nMANUAL WEIGHT PROFILES")

    for result in manual_results:

        print(
            f"{result['configuration_id']}: "
            f"{result['summary']['strategy_changes']} changes"
        )

    print("\nTOP 10 WEIGHT-SENSITIVE DECISIONS")

    print(json.dumps(
        sensitive_decisions[:10],
        indent=4
    ))

    print("\nCROSS-CONFIGURATION VALIDATION")

    for name, success in checks.items():

        print(
            f"{name}: "
            f"{'PASS' if success else 'FAIL'}"
        )

    print(f"\nReport saved: {REPORT_PATH}")

    if not passed:

        raise SystemExit(1)

    return report


if __name__ == "__main__":

    main()