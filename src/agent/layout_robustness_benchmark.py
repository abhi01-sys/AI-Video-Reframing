import json
import math
import time
import random

from copy import deepcopy
from pathlib import Path
from collections import Counter
from statistics import mean

from src.agent.layout_weight_sensitivity import (
    FEATURES,
    BASELINE_WEIGHTS,
    calculate_score,
    rerank_decision,
    reproduce_baseline,
    decision_key
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

OUTPUT = Path("output")

SOURCE_PATH = (
    OUTPUT / "context_aware_layout_test.json"
)

SENSITIVITY_PATH = (
    OUTPUT / "layout_weight_sensitivity.json"
)

REPORT_PATH = (
    OUTPUT / "layout_robustness_benchmark.json"
)

RANDOM_SEED = 42

NOISE_LEVELS = (
    0.01,
    0.03,
    0.05,
    0.10
)

NOISE_REPETITIONS = 10

SHUFFLE_REPETITIONS = 10

SOFT_FEATURES = (
    "context_retention",
    "subject_prominence",
    "layout_stability"
)

EPSILON = 1e-8


# ==========================================
# 2. GENERAL UTILITIES
# ==========================================

def load_json(path):

    if not path.exists():

        raise FileNotFoundError(
            f"Required report missing: {path}"
        )

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def clamp(value, minimum=0.0, maximum=1.0):

    return max(
        minimum,
        min(value, maximum)
    )


def percentage(numerator, denominator):

    if denominator == 0:
        return None

    return 100 * numerator / denominator


def candidate_modes(decision):

    return {
        candidate["planning_mode"]

        for candidate in
        decision["ranked_candidates"]
    }


# ==========================================
# 3. FEATURE NOISE INJECTION
# ==========================================

def inject_noise(decision, noise_level, rng):

    modified = deepcopy(decision)

    for candidate in modified["ranked_candidates"]:

        features = candidate["features"]

        for feature in SOFT_FEATURES:

            value = features.get(feature)

            # Preserve missing evidence.
            if value is None:
                continue

            noise = rng.uniform(
                -noise_level,
                noise_level
            )

            features[feature] = clamp(
                value + noise
            )

    return modified


# ==========================================
# 4. FEATURE DROPOUT
# ==========================================

def drop_feature(decision, feature):

    modified = deepcopy(decision)

    for candidate in modified["ranked_candidates"]:

        # Effect support is mandatory when
        # an explicit effect is requested.
        if (
            feature == "effect_support"
            and modified["requested_effect"] != "none"
        ):

            continue

        candidate["features"][feature] = None

    return modified


def drop_all_scoring_evidence(decision):

    modified = deepcopy(decision)

    for candidate in modified["ranked_candidates"]:

        for feature in FEATURES:

            if (
                feature == "effect_support"
                and modified["requested_effect"] != "none"
            ):

                continue

            candidate["features"][feature] = None

    return modified


# ==========================================
# 5. CANDIDATE ORDER PERTURBATION
# ==========================================

def shuffle_candidates(decision, rng):

    modified = deepcopy(decision)

    rng.shuffle(
        modified["ranked_candidates"]
    )

    return modified


# ==========================================
# 6. SAFE RANKING
# ==========================================

def safe_rank(decision):

    prepared = deepcopy(decision)

    eligible = []

    for candidate in prepared["ranked_candidates"]:

        # Hard constraints remain mandatory.
        if candidate["eligible"] is not True:
            continue

        if candidate["geometry_valid"] is not True:
            continue

        if prepared["preserve_context"]:

            if candidate["full_source_preserved"] is not True:
                continue

        if prepared["requested_effect"] != "none":

            support = candidate["features"].get(
                "effect_support"
            )

            if support != 1.0:
                continue

        # Effect support alone is insufficient
        # for meaningful layout comparison.
        available_soft_features = [

            candidate["features"].get(feature)

            for feature in SOFT_FEATURES

            if candidate["features"].get(feature)
            is not None
        ]

        if not available_soft_features:
            continue

        eligible.append(candidate)

    prepared["ranked_candidates"] = eligible

    return rerank_decision(
        prepared,
        BASELINE_WEIGHTS
    )


# ==========================================
# 7. HARD CONSTRAINT AUDIT
# ==========================================

def audit_decision(original, modified, result):

    errors = []

    original_candidates = {
        candidate["planning_mode"]: candidate

        for candidate in
        original["ranked_candidates"]
    }

    protected_fields = (
        "scene_id",
        "aspect_ratio",
        "selected_objects",
        "eligible",
        "geometry_valid",
        "requested_effect",
        "preserve_context",
        "full_source_preserved",
        "geometry_coverage_percent",
        "visible_layout_switches"
    )

    for candidate in modified["ranked_candidates"]:

        mode = candidate["planning_mode"]

        source = original_candidates.get(mode)

        if source is None:

            errors.append(
                "New candidate introduced."
            )

            continue

        for field in protected_fields:

            if candidate[field] != source[field]:

                errors.append(
                    f"Protected field changed: {field}"
                )

        if original["requested_effect"] != "none":

            if (
                candidate["features"].get("effect_support")
                != source["features"].get("effect_support")
            ):

                errors.append(
                    "Mandatory effect support changed."
                )

    selected = result["selected_strategy"]

    if selected is not None:

        if selected not in original_candidates:

            errors.append(
                "Ineligible strategy selected."
            )

        else:

            candidate = original_candidates[selected]

            if candidate["geometry_valid"] is not True:

                errors.append(
                    "Invalid geometry selected."
                )

            if candidate["eligible"] is not True:

                errors.append(
                    "Rejected candidate selected."
                )

            if original["preserve_context"]:

                if candidate["full_source_preserved"] is not True:

                    errors.append(
                        "Context requirement violated."
                    )

            if original["requested_effect"] != "none":

                if candidate["features"].get("effect_support") != 1.0:

                    errors.append(
                        "Unsupported effect selected."
                    )

    if (
        original["selection_status"] != "selected"
        and selected is not None
    ):

        errors.append(
            "Original abstention overridden."
        )

    return {
        "passed": not errors,
        "errors": errors
    }


# ==========================================
# 8. EVALUATE ONE EXPERIMENT
# ==========================================

def evaluate_experiment(
    original,
    modified,
    experiment_type,
    configuration,
    repetition
):

    result = safe_rank(modified)

    audit = audit_decision(
        original,
        modified,
        result
    )

    original_strategy = original[
        "selected_strategy"
    ]

    selected_strategy = result[
        "selected_strategy"
    ]

    original_selected = (
        original_strategy is not None
    )

    selected = (
        selected_strategy is not None
    )

    return {
        "scene_id": original["scene_id"],

        "aspect_ratio": original["aspect_ratio"],

        "selected_objects":
            original["selected_objects"],

        "scenario": original["scenario"],

        "experiment_type": experiment_type,

        "configuration": configuration,

        "repetition": repetition,

        "baseline_strategy": original_strategy,

        "selected_strategy": selected_strategy,

        "baseline_selected": original_selected,

        "selected": selected,

        "strategy_changed": (
            original_strategy != selected_strategy
        ),

        "new_abstention": (
            original_selected and not selected
        ),

        "recovered_abstention": (
            not original_selected and selected
        ),

        "competitive_decision": (
            len(original["ranked_candidates"]) > 1
        ),

        "selected_score":
            result["selected_score"],

        "score_margin":
            result["score_margin"],

        "eligible_candidate_count":
            result["eligible_candidate_count"],

        "constraints_preserved":
            audit["passed"],

        "errors":
            audit["errors"],

        "execution_verified": False
    }


# ==========================================
# 9. EXPERIMENT SUMMARY
# ==========================================

def summarize(results):

    total = len(results)

    changes = sum(
        result["strategy_changed"]
        for result in results
    )

    competitive = [
        result

        for result in results

        if result["competitive_decision"]
    ]

    competitive_changes = sum(
        result["strategy_changed"]
        for result in competitive
    )

    selected = [
        result

        for result in results

        if result["selected"]
    ]

    margins = [
        result["score_margin"]

        for result in results

        if result["score_margin"] is not None
    ]

    return {
        "experiments": total,

        "unchanged_decisions":
            total - changes,

        "changed_decisions": changes,

        "agreement_percent":
            percentage(total - changes, total),

        "competitive_experiments":
            len(competitive),

        "competitive_changes":
            competitive_changes,

        "competitive_agreement_percent":
            percentage(
                len(competitive) - competitive_changes,
                len(competitive)
            ),

        "successful_selections":
            len(selected),

        "abstentions":
            total - len(selected),

        "new_abstentions": sum(
            result["new_abstention"]
            for result in results
        ),

        "recovered_abstentions": sum(
            result["recovered_abstention"]
            for result in results
        ),

        "constraint_violations": sum(
            not result["constraints_preserved"]
            for result in results
        ),

        "mean_score_margin": (
            mean(margins)
            if margins else None
        ),

        "strategy_distribution": dict(
            Counter(
                result["selected_strategy"]
                or "abstained"

                for result in results
            )
        )
    }


# ==========================================
# 10. NOISE BENCHMARK
# ==========================================

def run_noise_benchmark(decisions):

    results = {}

    for level in NOISE_LEVELS:

        experiments = []

        for repetition in range(NOISE_REPETITIONS):

            # Same seed sequence across noise
            # levels supports paired comparison.
            rng = random.Random(
                RANDOM_SEED + repetition
            )

            for decision in decisions:

                modified = inject_noise(
                    decision,
                    level,
                    rng
                )

                experiments.append(
                    evaluate_experiment(
                        decision,
                        modified,
                        "noise",
                        level,
                        repetition
                    )
                )

        results[str(level)] = {
            "summary": summarize(experiments),
            "results": experiments
        }

    return results


# ==========================================
# 11. MISSING EVIDENCE BENCHMARK
# ==========================================

def run_dropout_benchmark(decisions):

    results = {}

    for feature in FEATURES:

        experiments = []

        for decision in decisions:

            modified = drop_feature(
                decision,
                feature
            )

            experiments.append(
                evaluate_experiment(
                    decision,
                    modified,
                    "feature_dropout",
                    feature,
                    0
                )
            )

        results[feature] = {
            "summary": summarize(experiments),
            "results": experiments
        }

    experiments = []

    for decision in decisions:

        modified = drop_all_scoring_evidence(
            decision
        )

        experiments.append(
            evaluate_experiment(
                decision,
                modified,
                "feature_dropout",
                "all_soft_evidence",
                0
            )
        )

    results["all_soft_evidence"] = {
        "summary": summarize(experiments),
        "results": experiments
    }

    return results


# ==========================================
# 12. ORDER INVARIANCE BENCHMARK
# ==========================================

def run_order_benchmark(decisions):

    experiments = []

    for repetition in range(SHUFFLE_REPETITIONS):

        rng = random.Random(
            RANDOM_SEED + 1000 + repetition
        )

        for decision in decisions:

            modified = shuffle_candidates(
                decision,
                rng
            )

            experiments.append(
                evaluate_experiment(
                    decision,
                    modified,
                    "candidate_shuffle",
                    "random_permutation",
                    repetition
                )
            )

    return {
        "summary": summarize(experiments),
        "results": experiments
    }


# ==========================================
# 13. SYNTHETIC TEST CANDIDATES
# ==========================================

def build_candidate(mode, prominence):

    return {
        "scene_id": 1,

        "aspect_ratio": "9:16",

        "selected_objects": ["A"],

        "planning_mode": mode,

        "requested_effect": "none",

        "preserve_context": False,

        "eligible": True,

        "geometry_valid": True,

        "full_source_preserved": (
            mode == "full_source"
        ),

        "geometry_coverage_percent": 100.0,

        "visible_layout_switches": 0,

        "features": {
            "context_retention": 0.5,
            "subject_prominence": prominence,
            "layout_stability": 1.0,
            "effect_support": None
        }
    }


def build_synthetic_decision():

    return {
        "scene_id": 1,

        "aspect_ratio": "9:16",

        "selected_objects": ["A"],

        "scenario": "balanced",

        "requested_effect": "none",

        "preserve_context": False,

        "selection_status": "selected",

        "selected_strategy": "full_source",

        "ranked_candidates": [
            build_candidate(
                "single_subject",
                0.5
            ),

            build_candidate(
                "full_source",
                0.5
            )
        ],

        "rejected_candidates": []
    }


# ==========================================
# 14. OFFLINE AND NEAR-TIE TESTS
# ==========================================

def run_offline_tests():

    source = build_synthetic_decision()

    snapshot = deepcopy(source)

    original = safe_rank(source)

    noisy = inject_noise(
        source,
        0.1,
        random.Random(42)
    )

    noisy_again = inject_noise(
        source,
        0.1,
        random.Random(42)
    )

    reversed_source = deepcopy(source)

    reversed_source["ranked_candidates"].reverse()

    reversed_result = safe_rank(
        reversed_source
    )

    dropout = drop_feature(
        source,
        "subject_prominence"
    )

    empty = drop_all_scoring_evidence(
        source
    )

    empty_result = safe_rank(empty)

    near_tie = deepcopy(source)

    near_tie["ranked_candidates"][0][
        "features"
    ]["subject_prominence"] = 0.5001

    near_tie_result = safe_rank(
        near_tie
    )

    invalid = deepcopy(source)

    invalid["ranked_candidates"][0][
        "geometry_valid"
    ] = False

    invalid["ranked_candidates"][0][
        "features"
    ]["subject_prominence"] = 1.0

    invalid_result = safe_rank(invalid)

    protected = deepcopy(source)

    protected["requested_effect"] = "blur"

    for candidate in protected["ranked_candidates"]:

        candidate["requested_effect"] = "blur"

        candidate["features"]["effect_support"] = 1.0

    protected_dropout = drop_feature(
        protected,
        "effect_support"
    )

    tests = {
        "lower_clamp":
            clamp(-0.2) == 0,

        "upper_clamp":
            clamp(1.2) == 1,

        "valid_clamp":
            clamp(0.5) == 0.5,

        "source_immutability":
            source == snapshot,

        "seed_reproducibility":
            noisy == noisy_again,

        "noise_feature_bounds":
            all(
                0 <= value <= 1

                for candidate in
                noisy["ranked_candidates"]

                for value in
                candidate["features"].values()

                if value is not None
            ),

        "noise_magnitude":
            all(
                abs(
                    modified["features"][feature]
                    - original_candidate["features"][feature]
                ) <= 0.1 + EPSILON

                for modified, original_candidate in zip(
                    noisy["ranked_candidates"],
                    source["ranked_candidates"]
                )

                for feature in SOFT_FEATURES
            ),

        "missing_evidence_preserved":
            all(
                candidate["features"]["effect_support"]
                is None

                for candidate in
                noisy["ranked_candidates"]
            ),

        "exact_tie_margin":
            math.isclose(
                original["score_margin"],
                0.0,
                abs_tol=EPSILON
            ),

        "tie_order_invariance":
            original["selected_strategy"]
            == reversed_result["selected_strategy"],

        "deterministic_tie_break":
            original["selected_strategy"]
            == "full_source",

        "near_tie_correct_ranking":
            near_tie_result["selected_strategy"]
            == "single_subject",

        "near_tie_positive_margin":
            0 < near_tie_result["score_margin"] < 0.001,

        "feature_dropout":
            all(
                candidate["features"]["subject_prominence"]
                is None

                for candidate in
                dropout["ranked_candidates"]
            ),

        "complete_evidence_abstention":
            empty_result["selected_strategy"] is None,

        "invalid_geometry_rejected":
            invalid_result["selected_strategy"]
            == "full_source",

        "mandatory_effect_protected":
            all(
                candidate["features"]["effect_support"]
                == 1.0

                for candidate in
                protected_dropout["ranked_candidates"]
            ),

        "constraint_audit":
            audit_decision(
                source,
                noisy,
                safe_rank(noisy)
            )["passed"],

        "modified_constraint_detected":
            not audit_decision(
                source,
                invalid,
                invalid_result
            )["passed"]
    }

    for name, passed in tests.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    return tests


# ==========================================
# 15. DECISION ROBUSTNESS ANALYSIS
# ==========================================

def analyze_sensitive_decisions(results):

    grouped = {}

    for result in results:

        key = decision_key(result)

        if key not in grouped:

            grouped[key] = []

        grouped[key].append(result)

    analysis = []

    for key, experiments in grouped.items():

        summary = summarize(experiments)

        analysis.append({
            "scene_id": key[0],

            "aspect_ratio": key[1],

            "selected_objects": list(key[2]),

            "scenario": key[3],

            "baseline_strategy":
                experiments[0]["baseline_strategy"],

            "noise_experiments":
                len(experiments),

            "strategy_changes":
                summary["changed_decisions"],

            "agreement_percent":
                summary["agreement_percent"],

            "strategy_distribution":
                summary["strategy_distribution"]
        })

    analysis.sort(
        key=lambda result: (
            -result["strategy_changes"],
            result["scene_id"],
            result["aspect_ratio"]
        )
    )

    return analysis


# ==========================================
# 16. MAIN BENCHMARK
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 65)
    print("LAYOUT ROBUSTNESS BENCHMARK")
    print("=" * 65)

    offline_tests = run_offline_tests()

    if not all(offline_tests.values()):

        raise RuntimeError(
            "Offline tests failed."
        )

    source = load_json(SOURCE_PATH)

    sensitivity = load_json(
        SENSITIVITY_PATH
    )

    if source["phase"] != "9.7.7.4":

        raise ValueError(
            "Unexpected source report."
        )

    if sensitivity["phase"] != "9.7.8.2":

        raise ValueError(
            "Unexpected sensitivity report."
        )

    if not source["summary"][
        "context_aware_selection_passed"
    ]:

        raise RuntimeError(
            "Layout selection has not passed."
        )

    if not sensitivity["summary"][
        "layout_weight_sensitivity_passed"
    ]:

        raise RuntimeError(
            "Complete Chapter 103 first."
        )

    if sensitivity["baseline_weights"] != BASELINE_WEIGHTS:

        raise ValueError(
            "Baseline weight mismatch."
        )

    decisions = source["layout_decisions"]

    if not decisions:

        raise ValueError(
            "No layout decisions available."
        )

    if len({
        decision_key(decision)

        for decision in decisions

    }) != len(decisions):

        raise ValueError(
            "Duplicate decision identities."
        )

    source_snapshot = deepcopy(decisions)

    baseline = reproduce_baseline(
        decisions
    )

    if not baseline["passed"]:

        raise RuntimeError(
            "Baseline reproduction failed."
        )

    # Verify the additional safe-ranking
    # policy does not change baseline results.
    safe_baseline_passed = all(
        safe_rank(decision)["selected_strategy"]
        == decision["selected_strategy"]

        for decision in decisions
    )

    if not safe_baseline_passed:

        raise RuntimeError(
            "Safe-ranking baseline mismatch."
        )

    noise_results = run_noise_benchmark(
        decisions
    )

    dropout_results = run_dropout_benchmark(
        decisions
    )

    order_results = run_order_benchmark(
        decisions
    )

    all_noise = [

        experiment

        for group in noise_results.values()

        for experiment in group["results"]
    ]

    all_dropout = [

        experiment

        for group in dropout_results.values()

        for experiment in group["results"]
    ]

    all_order = order_results["results"]

    all_experiments = (
        all_noise
        + all_dropout
        + all_order
    )

    total_violations = sum(
        not experiment["constraints_preserved"]

        for experiment in all_experiments
    )

    checks = {
        "baseline_reproduced":
            baseline["passed"],

        "safe_baseline_reproduced":
            safe_baseline_passed,

        "noise_experiment_count":
            len(all_noise) == (
                len(decisions)
                * len(NOISE_LEVELS)
                * NOISE_REPETITIONS
            ),

        "dropout_experiment_count":
            len(all_dropout) == (
                len(decisions)
                * (len(FEATURES) + 1)
            ),

        "shuffle_experiment_count":
            len(all_order) == (
                len(decisions)
                * SHUFFLE_REPETITIONS
            ),

        "zero_constraint_violations":
            total_violations == 0,

        "order_invariance":
            all(
                not result["strategy_changed"]

                for result in all_order
            ),

        "complete_evidence_loss_abstention":
            all(
                not result["selected"]

                for result in dropout_results[
                    "all_soft_evidence"
                ]["results"]
            ),

        "original_abstentions_preserved":
            all(
                not result["recovered_abstention"]

                for result in all_experiments
            ),

        "noise_does_not_remove_evidence":
            all(
                not result["new_abstention"]

                for result in all_noise
            ),

        "source_immutability":
            decisions == source_snapshot
    }

    passed = all(checks.values())

    decision_analysis = (
        analyze_sensitive_decisions(all_noise)
    )

    summary = {
        "offline_tests":
            len(offline_tests),

        "passed_offline_tests":
            sum(offline_tests.values()),

        "source_decisions":
            len(decisions),

        "noise_experiments":
            len(all_noise),

        "dropout_experiments":
            len(all_dropout),

        "shuffle_experiments":
            len(all_order),

        "total_experiments":
            len(all_experiments),

        "constraint_violations":
            total_violations,

        "noise_agreement_percent":
            summarize(all_noise)[
                "agreement_percent"
            ],

        "shuffle_agreement_percent":
            order_results["summary"][
                "agreement_percent"
            ],

        "complete_evidence_loss_abstentions":
            dropout_results[
                "all_soft_evidence"
            ]["summary"]["abstentions"],

        "cross_stage_checks":
            len(checks),

        "passed_cross_stage_checks":
            sum(checks.values()),

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "rendering_verified": False,

        "layout_robustness_passed":
            passed,

        "ready_for_final_layout_report":
            passed,

        "processing_seconds":
            time.perf_counter() - start
    }

    report = {
        "schema_version": "1.0",

        "phase": "9.7.8.3",

        "configuration": {
            "random_seed": RANDOM_SEED,

            "noise_levels": NOISE_LEVELS,

            "noise_repetitions":
                NOISE_REPETITIONS,

            "shuffle_repetitions":
                SHUFFLE_REPETITIONS,

            "weights": BASELINE_WEIGHTS,

            "soft_features": SOFT_FEATURES
        },

        "summary": summary,

        "offline_tests": offline_tests,

        "baseline_validation": baseline,

        "cross_stage_checks": checks,

        "noise_summaries": {
            key: group["summary"]

            for key, group in noise_results.items()
        },

        "dropout_summaries": {
            key: group["summary"]

            for key, group in dropout_results.items()
        },

        "order_summary":
            order_results["summary"],

        "decision_robustness":
            decision_analysis,

        "constraint_errors": [

            experiment

            for experiment in all_experiments

            if not experiment["constraints_preserved"]
        ],

        "limitations": [
            "Noise is injected into cached features.",

            "Noise does not simulate raw video corruption.",

            "Candidate eligibility is not recomputed.",

            "Mandatory effect evidence remains protected.",

            "Complete soft evidence loss causes abstention.",

            "Agreement does not represent ground-truth accuracy.",

            "Repeated experiments use the same source video.",

            "No actual video rendering is performed."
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

    print("\nNOISE BENCHMARK")

    for level, group in noise_results.items():

        result = group["summary"]

        print(
            f"Noise ±{level} | "
            f"Agreement: "
            f"{result['agreement_percent']:.2f}% | "
            f"Changes: "
            f"{result['changed_decisions']} | "
            f"Violations: "
            f"{result['constraint_violations']}"
        )

    print("\nFEATURE DROPOUT BENCHMARK")

    for feature, group in dropout_results.items():

        result = group["summary"]

        print(
            f"{feature} | "
            f"Agreement: "
            f"{result['agreement_percent']:.2f}% | "
            f"New abstentions: "
            f"{result['new_abstentions']}"
        )

    print("\nCROSS-STAGE VALIDATION")

    for name, success in checks.items():

        print(
            f"{name}: "
            f"{'PASS' if success else 'FAIL'}"
        )

    print("\nFINAL ROBUSTNESS SUMMARY")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print(f"\nReport saved: {REPORT_PATH}")

    if not passed:

        raise SystemExit(1)

    return report


if __name__ == "__main__":

    main()