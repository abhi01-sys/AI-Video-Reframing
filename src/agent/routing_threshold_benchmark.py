import json
import time
import math

from pathlib import Path
from copy import deepcopy
from collections import Counter

from .decision_router import DecisionRouter
from .dynamic_schema import get_eligible_object_ids
from .precondition_checker import check_preconditions

from .hybrid_reasoning_benchmark import (
    EvidencePipeline,
    TEST_INTENTS,
    LLMFirstRouter
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

THRESHOLDS = [
    0.01,
    0.025,
    0.05,
    0.075,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.40,
    0.50
]

BASELINE_THRESHOLD = 0.05

OUTPUT_PATH = Path(
    "output/routing_threshold_benchmark.json"
)

PREVIOUS_BENCHMARK_PATH = Path(
    "output/hybrid_reasoning_benchmark.json"
)

# ==========================================
# 2. LOAD PREVIOUS INFERENCE PERFORMANCE
# ==========================================

def load_previous_performance():

    with PREVIOUS_BENCHMARK_PATH.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        report = json.load(file)

    summary = report["strategy_summaries"]["llm_first"]

    calls = summary["llm_call_attempts"]

    latency = summary["average_llm_inference_seconds"]

    tokens = (
        summary["total_prompt_tokens"]
        + summary["total_completion_tokens"]
    )

    if type(calls) is not int or calls <= 0:
        raise ValueError(
            "Invalid previous LLM call count."
        )

    if (
        type(latency) not in (int, float)
        or not math.isfinite(latency)
        or latency <= 0
    ):
        raise ValueError(
            "Invalid previous inference latency."
        )

    return {
        "previous_llm_calls": calls,
        "average_inference_seconds": latency,
        "average_tokens_per_call": tokens / calls
    }

# ==========================================
# 3. BUILD SHARED REAL-VIDEO EVIDENCE
# ==========================================

def build_shared_cases(pipeline):

    cases = []

    for intent_name, intent in TEST_INTENTS.items():

        for scene_id in sorted(
            pipeline.scene_frame_counts
        ):

            evidence = pipeline.build(
                scene_id,
                intent
            )

            cases.append({
                "test_id": (
                    f"{intent_name}_scene_{scene_id}"
                ),
                "intent_name": intent_name,
                "scene_id": scene_id,
                "evidence": evidence
            })

    return cases

def get_router_inputs(case):

    evidence = case["evidence"]

    return (
        evidence["context"],
        evidence["ranking"],
        evidence["selection"],
        evidence["semantic"]
    )

# ==========================================
# 4. DECISION SIGNATURE
# ==========================================

def decision_signature(decision):

    alternatives = tuple(sorted(

        tuple(sorted(group))

        for group in decision["allowed_alternatives"]
    ))

    return (
        decision["route"],
        decision["decision_status"],
        tuple(sorted(decision["selected_objects"])),
        alternatives
    )

# ==========================================
# 5. INDEPENDENT ROUTING VALIDATION
# ==========================================

def validate_decision(
    decision,
    case,
    temporal_analyzer
):

    evidence = case["evidence"]

    context = evidence["context"]

    intent = context["intent"]

    eligible_ids = set(
        get_eligible_object_ids(context)
    )

    selected = decision["selected_objects"]

    alternatives = decision["allowed_alternatives"]

    status = decision["decision_status"]

    llm_required = decision["llm_required"]

    precondition = check_preconditions(context)

    checks = {

        "scene_id_matches": (
            decision["scene_id"]
            == context["scene_id"]
        ),

        "instruction_matches": (
            decision["instruction"]
            == intent["original_instruction"]
        ),

        "valid_route": (
            decision["route"]
            in ("deterministic", "llm")
        ),

        "llm_flag_consistent": (
            llm_required
            == (decision["route"] == "llm")
        ),

        "selected_objects_eligible": (
            set(selected).issubset(eligible_ids)
        ),

        "selected_objects_unique": (
            len(selected) == len(set(selected))
        ),

        "alternatives_eligible": all(

            bool(group)
            and set(group).issubset(eligible_ids)

            for group in alternatives
        ),

        "alternative_objects_unique": all(

            len(group) == len(set(group))

            for group in alternatives
        ),

        "alternatives_unique": (

            len(alternatives)

            == len({
                tuple(sorted(group))
                for group in alternatives
            })
        ),

        "selection_status_consistent": (
            bool(selected) == (status == "selected")
        ),

        "pending_llm_status_consistent": (
            llm_required == (status == "pending_llm")
        ),

        "llm_has_multiple_alternatives": (
            not llm_required
            or len(alternatives) >= 2
        ),

        "llm_has_no_final_selection": (
            not llm_required or not selected
        ),

        "deterministic_has_no_pending_alternatives": (
            llm_required or not alternatives
        ),

        "preconditions_respected": (

            precondition["proceed"]

            or (
                not selected
                and not alternatives
                and not llm_required
                and status == precondition["status"]
            )
        ),

        "specific_attribute_not_claimed": (

            intent["subject_mode"] != "specific"

            or (
                not selected
                and not llm_required
            )
        ),

        "attribute_not_verified": (
            decision["attribute_verified"] is False
        ),

        "physical_identity_not_verified": (
            decision["physical_identity_verified"] is False
        ),

        "execution_pending": (
            decision["execution_feasibility"] == "pending"
        )
    }

    requested_count = intent["subject_count"]

    groups_to_validate = []

    if selected:
        groups_to_validate.append(selected)

    groups_to_validate.extend(alternatives)

    for index, group in enumerate(groups_to_validate):

        checks[f"group_{index}_requested_count"] = (

            requested_count is None

            or len(group) == requested_count
        )

        checks[f"group_{index}_single_mode"] = (

            intent["subject_mode"] != "single"

            or len(group) == 1
        )

        checks[f"group_{index}_multiple_mode"] = (

            intent["subject_mode"] != "multiple"

            or len(group) >= 2
        )

        checks[f"group_{index}_trajectories_available"] = all(

            temporal_analyzer.get_track_frames(
                context["scene_id"],
                object_id
            )["status"] == "available"

            for object_id in group
        )

        if len(group) > 1:

            valid_groups = {

                tuple(sorted(item["object_ids"]))

                for item in evidence["selection"][
                    "ranked_valid_groups"
                ]
            }

            checks[f"group_{index}_temporal_validity"] = (

                tuple(sorted(group)) in valid_groups
            )

    if (
        intent["preserve_context"]
        and intent["target_category"] == "any"
        and precondition["proceed"]
    ):

        checks["context_preservation_respected"] = (

            status == "preserve_context"

            and not selected

            and not llm_required
        )

    return checks

# ==========================================
# 6. EVALUATE ONE THRESHOLD
# ==========================================

def evaluate_threshold(
    threshold,
    cases,
    temporal_analyzer,
    previous_performance,
    llm_first_call_count
):

    router = DecisionRouter(
        min_score_margin=threshold
    )

    records = []

    for case in cases:

        inputs = get_router_inputs(case)

        original_inputs = deepcopy(inputs)

        start = time.perf_counter()

        decision = router.route(*inputs)

        routing_seconds = (
            time.perf_counter() - start
        )

        checks = validate_decision(
            decision,
            case,
            temporal_analyzer
        )

        checks["input_unchanged"] = (
            inputs == original_inputs
        )

        repeated_decision = router.route(*inputs)

        checks["reproducible_decision"] = (
            decision == repeated_decision
        )

        checks["input_unchanged_after_repeat"] = (
            inputs == original_inputs
        )

        ranking = case["evidence"]["ranking"]

        records.append({

            "test_id": case["test_id"],

            "scene_id": case["scene_id"],

            "intent_name": case["intent_name"],

            "threshold": threshold,

            "score_margin": ranking[
                "top_two_score_margin"
            ],

            "top_candidate": ranking[
                "top_ranked_candidate_id"
            ],

            "routing_seconds": routing_seconds,

            "decision": decision,

            "checks": checks,

            "passed": all(checks.values())
        })

    total = len(records)

    llm_records = [

        record

        for record in records

        if record["decision"]["llm_required"]
    ]

    llm_calls = len(llm_records)

    alternative_counts = [

        len(record["decision"]["allowed_alternatives"])

        for record in llm_records
    ]

    total_routing_seconds = sum(

        record["routing_seconds"]

        for record in records
    )

    summary = {

        "threshold": threshold,

        "total_experiments": total,

        "passed_experiments": sum(

            record["passed"]

            for record in records
        ),

        "total_individual_checks": sum(

            len(record["checks"])

            for record in records
        ),

        "passed_individual_checks": sum(

            sum(record["checks"].values())

            for record in records
        ),

        "deterministic_routes": total - llm_calls,

        "llm_routes": llm_calls,

        "deterministic_routing_percent": (
            (total - llm_calls) / total * 100
        ),

        "llm_routing_percent": (
            llm_calls / total * 100
        ),

        "potential_llm_calls_avoided": (
            llm_first_call_count - llm_calls
        ),

        "potential_call_reduction_percent": (

            (
                llm_first_call_count - llm_calls
            ) / llm_first_call_count * 100

            if llm_first_call_count else None
        ),

        "estimated_inference_seconds": (

            llm_calls

            * previous_performance[
                "average_inference_seconds"
            ]
        ),

        "estimated_token_consumption": (

            llm_calls

            * previous_performance[
                "average_tokens_per_call"
            ]
        ),

        "average_alternatives_per_llm_route": (

            sum(alternative_counts)
            / len(alternative_counts)

            if alternative_counts else None
        ),

        "maximum_alternatives": (
            max(alternative_counts, default=0)
        ),

        "average_routing_ms": (
            total_routing_seconds / total * 1000
        ),

        "total_routing_seconds": (
            total_routing_seconds
        ),

        "decision_status_distribution": dict(

            Counter(

                record["decision"]["decision_status"]

                for record in records
            )
        ),

        "llm_escalation_cases": [

            {
                "test_id": record["test_id"],
                "scene_id": record["scene_id"],
                "score_margin": record["score_margin"],

                "allowed_alternatives": record[
                    "decision"
                ]["allowed_alternatives"]
            }

            for record in llm_records
        ]
    }

    return {
        "summary": summary,
        "records": records
    }

# ==========================================
# 7. COMPARE AGAINST DEFAULT THRESHOLD
# ==========================================

def compare_with_baseline(
    experiment,
    baseline
):

    current_records = {

        record["test_id"]: record

        for record in experiment["records"]
    }

    baseline_records = {

        record["test_id"]: record

        for record in baseline["records"]
    }

    if set(current_records) != set(baseline_records):

        raise ValueError(
            "Threshold configurations use different cases."
        )

    changed_routes = []

    changed_decisions = []

    changed_alternatives = []

    unchanged_deterministic_selections = 0

    for test_id in current_records:

        current = current_records[test_id]["decision"]

        original = baseline_records[test_id]["decision"]

        if current["route"] != original["route"]:

            changed_routes.append(test_id)

        if (
            decision_signature(current)
            != decision_signature(original)
        ):

            changed_decisions.append(test_id)

        current_alternatives = {

            tuple(sorted(group))

            for group in current["allowed_alternatives"]
        }

        original_alternatives = {

            tuple(sorted(group))

            for group in original["allowed_alternatives"]
        }

        if current_alternatives != original_alternatives:

            changed_alternatives.append(test_id)

        if (

            current["route"] == "deterministic"

            and original["route"] == "deterministic"

            and current["decision_status"] == "selected"

            and original["decision_status"] == "selected"

            and set(current["selected_objects"])
            == set(original["selected_objects"])
        ):

            unchanged_deterministic_selections += 1

    total = len(current_records)

    return {

        "baseline_threshold": BASELINE_THRESHOLD,

        "changed_route_count": len(changed_routes),

        "changed_route_cases": changed_routes,

        "changed_decision_count": len(changed_decisions),

        "changed_decision_cases": changed_decisions,

        "changed_alternative_count": len(
            changed_alternatives
        ),

        "changed_alternative_cases": changed_alternatives,

        "routing_agreement_percent": (

            (total - len(changed_routes))
            / total * 100
        ),

        "decision_signature_agreement_percent": (

            (total - len(changed_decisions))
            / total * 100
        ),

        "unchanged_deterministic_selections": (
            unchanged_deterministic_selections
        )
    }

# ==========================================
# 8. CROSS-THRESHOLD VALIDATION
# ==========================================

def validate_threshold_progression(experiments):

    checks = {}

    ordered = sorted(

        experiments,

        key=lambda item: item["summary"]["threshold"]
    )

    for lower, higher in zip(
        ordered,
        ordered[1:]
    ):

        low_threshold = lower["summary"]["threshold"]

        high_threshold = higher["summary"]["threshold"]

        prefix = (
            f"{low_threshold}_to_{high_threshold}"
        )

        low_records = {

            record["test_id"]: record["decision"]

            for record in lower["records"]
        }

        high_records = {

            record["test_id"]: record["decision"]

            for record in higher["records"]
        }

        low_llm_cases = {

            test_id

            for test_id, decision in low_records.items()

            if decision["llm_required"]
        }

        high_llm_cases = {

            test_id

            for test_id, decision in high_records.items()

            if decision["llm_required"]
        }

        checks[f"{prefix}_same_cases"] = (
            set(low_records) == set(high_records)
        )

        checks[f"{prefix}_monotonic_llm_routing"] = (
            low_llm_cases.issubset(high_llm_cases)
        )

        alternatives_monotonic = True

        for test_id in low_llm_cases:

            if test_id not in high_llm_cases:

                alternatives_monotonic = False
                break

            low_groups = {

                tuple(sorted(group))

                for group in low_records[test_id][
                    "allowed_alternatives"
                ]
            }

            high_groups = {

                tuple(sorted(group))

                for group in high_records[test_id][
                    "allowed_alternatives"
                ]
            }

            if not low_groups.issubset(high_groups):

                alternatives_monotonic = False
                break

        checks[f"{prefix}_monotonic_alternatives"] = (
            alternatives_monotonic
        )

        checks[f"{prefix}_terminal_decisions_stable"] = all(

            decision_signature(low_records[test_id])

            == decision_signature(high_records[test_id])

            for test_id in low_records

            if low_records[test_id]["decision_status"]
            not in ("selected", "pending_llm")
        )

    return {
        "total_checks": len(checks),
        "passed_checks": sum(checks.values()),
        "passed": all(checks.values()),
        "checks": checks
    }

# ==========================================
# 9. COMPARE BASELINE WITH PREVIOUS REPORT
# ==========================================

def verify_previous_baseline(baseline):

    with PREVIOUS_BENCHMARK_PATH.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        previous_report = json.load(file)

    previous_routes = {

        item["test_id"]: item["routing_decision"]

        for item in previous_report["routing_records"]

        if item["strategy"] == "hybrid"
    }

    current_routes = {

        item["test_id"]: item["decision"]

        for item in baseline["records"]
    }

    same_cases = (
        set(previous_routes) == set(current_routes)
    )

    mismatches = []

    for test_id in (
        set(previous_routes) & set(current_routes)
    ):

        if (

            decision_signature(previous_routes[test_id])

            != decision_signature(current_routes[test_id])
        ):

            mismatches.append(test_id)

    return {

        "same_cases": same_cases,

        "previous_case_count": len(previous_routes),

        "current_case_count": len(current_routes),

        "mismatch_count": len(mismatches),

        "mismatched_cases": sorted(mismatches),

        "passed": same_cases and not mismatches
    }

# ==========================================
# 10. MAIN BENCHMARK
# ==========================================

def main():

    benchmark_start = time.perf_counter()

    print("=" * 70)
    print("ROUTING THRESHOLD SENSITIVITY BENCHMARK")
    print("=" * 70)

    previous_performance = (
        load_previous_performance()
    )

    pipeline = EvidencePipeline()

    cases = build_shared_cases(pipeline)

    llm_first_router = LLMFirstRouter()

    llm_first_call_count = sum(

        llm_first_router.route(
            *get_router_inputs(case)
        )["llm_required"]

        for case in cases
    )

    experiments = []

    for threshold in THRESHOLDS:

        experiment = evaluate_threshold(

            threshold,

            cases,

            pipeline.temporal_analyzer,

            previous_performance,

            llm_first_call_count
        )

        experiments.append(experiment)

        summary = experiment["summary"]

        print(
            f"\nThreshold: {threshold:.3f}"
            f" | Passed: "
            f"{summary['passed_experiments']}/"
            f"{summary['total_experiments']}"
            f" | LLM routes: {summary['llm_routes']}"
            f" | Deterministic: "
            f"{summary['deterministic_routes']}"
        )

        for item in summary["llm_escalation_cases"]:

            print(
                f"  {item['test_id']}"
                f" | Margin: {item['score_margin']}"
                f" | Alternatives: "
                f"{item['allowed_alternatives']}"
            )

    baseline = next(

        experiment

        for experiment in experiments

        if experiment["summary"]["threshold"]
        == BASELINE_THRESHOLD
    )

    for experiment in experiments:

        experiment["baseline_comparison"] = (

            compare_with_baseline(
                experiment,
                baseline
            )
        )

    progression = validate_threshold_progression(
        experiments
    )

    baseline_verification = verify_previous_baseline(
        baseline
    )

    total_experiments = sum(

        item["summary"]["total_experiments"]

        for item in experiments
    )

    passed_experiments = sum(

        item["summary"]["passed_experiments"]

        for item in experiments
    )

    total_checks = sum(

        item["summary"]["total_individual_checks"]

        for item in experiments
    )

    passed_checks = sum(

        item["summary"]["passed_individual_checks"]

        for item in experiments
    )

    benchmark_passed = (

        total_experiments == passed_experiments

        and total_checks == passed_checks

        and progression["passed"]

        and baseline_verification["passed"]
    )

    report = {

        "summary": {

            "total_scenes": len(
                pipeline.scene_frame_counts
            ),

            "total_intents": len(TEST_INTENTS),

            "unique_cases": len(cases),

            "threshold_configurations": len(
                THRESHOLDS
            ),

            "baseline_threshold": BASELINE_THRESHOLD,

            "total_routing_experiments": (
                total_experiments
            ),

            "passed_routing_experiments": (
                passed_experiments
            ),

            "failed_routing_experiments": (
                total_experiments - passed_experiments
            ),

            "total_individual_checks": total_checks,

            "passed_individual_checks": passed_checks,

            "cross_threshold_checks": (
                progression["total_checks"]
            ),

            "passed_cross_threshold_checks": (
                progression["passed_checks"]
            ),

            "baseline_regression_passed": (
                baseline_verification["passed"]
            ),

            "llm_first_reference_calls": (
                llm_first_call_count
            ),

            "actual_llm_calls": 0,

            "new_vision_inference_calls": 0,

            "benchmark_passed": benchmark_passed,

            "total_benchmark_seconds": (
                time.perf_counter() - benchmark_start
            )
        },

        "previous_performance": previous_performance,

        "threshold_summaries": [

            {
                **item["summary"],

                "baseline_comparison": item[
                    "baseline_comparison"
                ]
            }

            for item in experiments
        ],

        "cross_threshold_validation": progression,

        "baseline_regression": baseline_verification,

        "experiments": experiments,

        "limitations": [

            "Routing-only sensitivity analysis.",

            "No live LLM decisions are generated.",

            "Inference latency and token usage are "
            "estimated from a previous benchmark.",

            "Actual token consumption depends on "
            "the number and content of alternatives.",

            "Only one video is evaluated.",

            "Threshold values are heuristic.",

            "Decision agreement does not measure "
            "ground-truth semantic accuracy.",

            "Pending LLM decisions are not final "
            "subject selections.",

            "No optimal threshold can be established "
            "without decision-quality evidence.",

            "Geometric and rendering feasibility "
            "remain unverified."
        ]
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_PATH.open(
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

    print("\n" + "=" * 70)
    print("FINAL BENCHMARK SUMMARY")
    print("=" * 70)

    print(json.dumps(
        report["summary"],
        indent=4
    ))

    print("\nThreshold comparison:")

    print(
        f"{'Threshold':<12}"
        f"{'LLM routes':<14}"
        f"{'Deterministic':<17}"
        f"{'Est. latency':<15}"
    )

    for item in report["threshold_summaries"]:

        print(
            f"{item['threshold']:<12.3f}"
            f"{item['llm_routes']:<14}"
            f"{item['deterministic_routes']:<17}"
            f"{item['estimated_inference_seconds']:<15.3f}"
        )

    print(f"\nReport saved: {OUTPUT_PATH}")

    if not benchmark_passed:
        raise SystemExit(1)

    return report

if __name__ == "__main__":

    main()