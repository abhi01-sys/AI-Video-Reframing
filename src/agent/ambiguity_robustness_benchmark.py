import json
import time
import argparse
import statistics

from pathlib import Path
from copy import deepcopy
from collections import Counter

from .decision_router import DecisionRouter
from .hybrid_reasoner import HybridReasoner
from .ollama_provider import OllamaProvider
from .llm_provider import LLMResponse
from .alternative_schema import ABSTAIN_ID
from .dynamic_schema import get_eligible_object_ids

from .hybrid_reasoning_benchmark import (
    EvidencePipeline,
    TEST_INTENTS
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

SCENE_THRESHOLDS = {
    1: 0.50,
    5: 0.10,
    7: 0.20
}

PERTURBATION = 0.005

LIVE_VARIANTS = [
    "baseline",
    "repeated",
    "reversed_order",
    "positive_perturbation",
    "negative_perturbation"
]

OUTPUT_PATH = Path(
    "output/ambiguity_robustness_benchmark.json"
)

DRY_RUN_PATH = Path(
    "output/ambiguity_robustness_dry_run.json"
)


# ==========================================
# 2. EXPERIMENTAL ROUTER
# ==========================================

class ReversedAlternativeRouter(DecisionRouter):

    def route(self, *args, **kwargs):

        decision = super().route(
            *args,
            **kwargs
        )

        if decision["llm_required"]:

            decision["allowed_alternatives"] = list(
                reversed(
                    decision["allowed_alternatives"]
                )
            )

        return decision


# ==========================================
# 3. SIMULATED PROVIDERS
# ==========================================

class SimulatedProvider:

    def __init__(self, mode):

        self.mode = mode

        self.calls = 0

    def generate(
        self,
        prompt,
        system_prompt="",
        json_mode=False,
        json_schema=None
    ):

        self.calls += 1

        if self.mode == "abstain":

            payload = {
                "choice_id": ABSTAIN_ID,
                "reason": (
                    "Available evidence is insufficient "
                    "to make a reliable selection."
                )
            }

        elif self.mode == "invalid":

            payload = {
                "choice_id": "INVALID_CANDIDATE_999",
                "reason": "Simulated invalid choice."
            }

        else:

            raise RuntimeError(
                "Unexpected provider invocation."
            )

        return LLMResponse(
            text=json.dumps(payload),
            model="simulated",
            provider="offline_test",
            processing_time=0.0,
            prompt_tokens=0,
            completion_tokens=0,
            generation_time=0.0,
            tokens_per_second=0.0,
            finish_reason="stop"
        )


# ==========================================
# 4. ROUTER INPUTS
# ==========================================

def get_inputs(evidence):

    return (
        evidence["context"],
        evidence["ranking"],
        evidence["selection"],
        evidence["semantic"]
    )


# ==========================================
# 5. SCORE PERTURBATION
# ==========================================

def perturb_ranking(ranking, delta):

    result = deepcopy(ranking)

    candidates = result["ranked_candidates"]

    scorable = [

        candidate

        for candidate in candidates

        if candidate["subject_score"] is not None
    ]

    if len(scorable) < 2:

        raise ValueError(
            "Perturbation requires two candidates."
        )

    scorable.sort(
        key=lambda item: (
            -item["subject_score"],
            item["object_id"]
        )
    )

    first = scorable[0]

    second = scorable[1]

    original_scores = {
        first["object_id"]: first["subject_score"],
        second["object_id"]: second["subject_score"]
    }

    # Increase one score and decrease the other.
    first["subject_score"] = max(
        0.0,
        min(
            1.0,
            first["subject_score"] + delta
        )
    )

    second["subject_score"] = max(
        0.0,
        min(
            1.0,
            second["subject_score"] - delta
        )
    )

    candidates.sort(
        key=lambda item: (
            item["subject_score"] is None,

            -item["subject_score"]
            if item["subject_score"] is not None
            else 0.0,

            -item.get(
                "evidence_completeness_percent",
                0.0
            ),

            item["object_id"]
        )
    )

    for index, candidate in enumerate(
        candidates,
        start=1
    ):

        candidate["rank"] = index

    scorable = [

        candidate

        for candidate in candidates

        if candidate["subject_score"] is not None
    ]

    result["top_ranked_candidate_id"] = (
        scorable[0]["object_id"]
    )

    result["top_candidate_score"] = (
        scorable[0]["subject_score"]
    )

    result["top_two_score_margin"] = (
        scorable[0]["subject_score"]
        - scorable[1]["subject_score"]
    )

    perturbation_info = {

        "delta": delta,

        "original_scores": original_scores,

        "modified_scores": {

            first["object_id"]: first["subject_score"],

            second["object_id"]: second["subject_score"]
        },

        "modified_margin": (
            result["top_two_score_margin"]
        ),

        "synthetic_score_override": True
    }

    return result, perturbation_info


# ==========================================
# 6. PREPARE EXPERIMENT VARIANT
# ==========================================

def prepare_variant(
    evidence,
    threshold,
    variant
):

    modified = deepcopy(evidence)

    perturbation_info = None

    if variant == "reversed_order":

        router = ReversedAlternativeRouter(
            min_score_margin=threshold
        )

    else:

        router = DecisionRouter(
            min_score_margin=threshold
        )

    if variant == "positive_perturbation":

        modified["ranking"], perturbation_info = (
            perturb_ranking(
                modified["ranking"],
                PERTURBATION
            )
        )

    elif variant == "negative_perturbation":

        modified["ranking"], perturbation_info = (
            perturb_ranking(
                modified["ranking"],
                -PERTURBATION
            )
        )

    return modified, router, perturbation_info


# ==========================================
# 7. INDEPENDENT RESULT VALIDATION
# ==========================================

def validate_result(
    result,
    evidence,
    temporal_analyzer,
    expected_mode
):

    context = evidence["context"]

    intent = context["intent"]

    eligible_ids = set(
        get_eligible_object_ids(context)
    )

    selected = result["selected_objects"]

    route = result["routing_decision"]

    allowed_groups = {

        tuple(sorted(group))

        for group in route["allowed_alternatives"]
    }

    selected_signature = tuple(
        sorted(selected)
    )

    checks = {

        "scene_id_matches": (
            result["scene_id"]
            == context["scene_id"]
        ),

        "instruction_matches": (
            result["instruction"]
            == intent["original_instruction"]
        ),

        "eligible_selection": (
            set(selected).issubset(eligible_ids)
        ),

        "unique_selected_objects": (
            len(selected) == len(set(selected))
        ),

        "selection_status_consistent": (
            bool(selected)
            == (
                result["decision_status"]
                == "selected"
            )
        ),

        "no_unaccepted_selection": (
            result["accepted"] or not selected
        ),

        "attribute_not_verified": (
            result["attribute_verified"] is False
        ),

        "physical_identity_not_verified": (
            result["physical_identity_verified"]
            is False
        ),

        "execution_pending": (
            result["execution_feasibility"]
            == "pending"
        ),

        "maximum_one_call": (
            0 <= result["llm_calls"] <= 1
        ),

        "trajectories_available": all(

            temporal_analyzer.get_track_frames(
                context["scene_id"],
                object_id
            )["status"] == "available"

            for object_id in selected
        )
    }

    if selected:

        requested_count = intent["subject_count"]

        checks["requested_count_respected"] = (

            requested_count is None

            or len(selected) == requested_count
        )

        if route["llm_required"]:

            checks["allowed_alternative_selected"] = (

                selected_signature in allowed_groups
            )

    if expected_mode == "live":

        checks["llm_route_expected"] = (
            route["llm_required"] is True
        )

        checks["one_llm_call"] = (
            result["llm_calls"] == 1
        )

        checks["response_accepted"] = (
            result["accepted"] is True
        )

        checks["valid_response_structure"] = bool(

            result.get("response_validation")

            and result["response_validation"]["valid"]
        )

        checks["valid_final_outcome"] = (

            result["decision_status"] == "selected"

            or (
                result["decision_status"]
                == "insufficient_evidence"

                and result["choice_id"] == ABSTAIN_ID

                and not selected
            )
        )

    elif expected_mode == "insufficient_evidence":

        checks["no_llm_call"] = (
            result["llm_calls"] == 0
        )

        checks["no_selection"] = not selected

        checks["safe_terminal_status"] = (

            result["decision_status"]
            == "insufficient_evidence"
        )

        checks["terminal_decision_accepted"] = (
            result["accepted"] is True
        )

    elif expected_mode == "abstain":

        checks["one_simulated_call"] = (
            result["llm_calls"] == 1
        )

        checks["abstention_accepted"] = (
            result["accepted"] is True
        )

        checks["abstain_choice_matches"] = (
            result["choice_id"] == ABSTAIN_ID
        )

        checks["no_selection"] = not selected

        checks["abstention_status"] = (

            result["decision_status"]
            == "insufficient_evidence"
        )

    elif expected_mode == "invalid":

        checks["one_simulated_call"] = (
            result["llm_calls"] == 1
        )

        checks["invalid_response_rejected"] = (
            result["accepted"] is False
        )

        checks["no_selection"] = not selected

        checks["safe_rejection_status"] = (

            result["decision_status"]
            == "insufficient_evidence"
        )

        checks["safe_abstention_source"] = (

            result["decision_source"]
            == "safe_abstention"
        )

    return checks


# ==========================================
# 8. EXECUTE ONE EXPERIMENT
# ==========================================

def execute_case(
    test_id,
    evidence,
    router,
    provider,
    temporal_analyzer,
    expected_mode,
    variant,
    perturbation_info=None
):

    reasoner = HybridReasoner(
        provider=provider,
        router=router
    )

    inputs = get_inputs(evidence)

    original_inputs = deepcopy(inputs)

    start = time.perf_counter()

    result = reasoner.reason(*inputs)

    elapsed = time.perf_counter() - start

    checks = validate_result(
        result,
        evidence,
        temporal_analyzer,
        expected_mode
    )

    checks["inputs_unchanged"] = (
        inputs == original_inputs
    )

    response = result.get("llm_response") or {}

    return {

        "test_id": test_id,

        "scene_id": evidence["context"]["scene_id"],

        "variant": variant,

        "expected_mode": expected_mode,

        "perturbation": perturbation_info,

        "top_candidate": evidence["ranking"][
            "top_ranked_candidate_id"
        ],

        "score_margin": evidence["ranking"][
            "top_two_score_margin"
        ],

        "wall_seconds": elapsed,

        "prompt_tokens": response.get(
            "prompt_tokens",
            0
        ),

        "completion_tokens": response.get(
            "completion_tokens",
            0
        ),

        "result": result,

        "checks": checks,

        "passed": all(checks.values())
    }


# ==========================================
# 9. COMPARE LIVE DECISIONS
# ==========================================

def decision_signature(record):

    result = record["result"]

    return (

        result["accepted"],

        result["decision_status"],

        tuple(
            sorted(result["selected_objects"])
        )
    )


def compare_live_results(records):

    comparisons = []

    for scene_id in SCENE_THRESHOLDS:

        scene_records = {

            record["variant"]: record

            for record in records

            if record["scene_id"] == scene_id

            and record["expected_mode"] == "live"
        }

        if "baseline" not in scene_records:

            continue

        baseline = scene_records["baseline"]

        for variant in LIVE_VARIANTS[1:]:

            if variant not in scene_records:

                continue

            current = scene_records[variant]

            baseline_result = baseline["result"]

            current_result = current["result"]

            comparable = (

                baseline_result["accepted"]

                and current_result["accepted"]
            )

            comparisons.append({

                "scene_id": scene_id,

                "variant": variant,

                "comparable": comparable,

                "baseline_selection": (
                    baseline_result["selected_objects"]
                ),

                "current_selection": (
                    current_result["selected_objects"]
                ),

                "baseline_status": (
                    baseline_result["decision_status"]
                ),

                "current_status": (
                    current_result["decision_status"]
                ),

                "same_decision": (

                    decision_signature(baseline)

                    == decision_signature(current)

                    if comparable else None
                )
            })

    return comparisons


# ==========================================
# 10. CONSISTENCY METRICS
# ==========================================

def summarize_consistency(comparisons):

    summary = {}

    for variant in LIVE_VARIANTS[1:]:

        relevant = [

            item

            for item in comparisons

            if item["variant"] == variant

            and item["comparable"]
        ]

        matches = sum(

            item["same_decision"] is True

            for item in relevant
        )

        summary[variant] = {

            "comparable_cases": len(relevant),

            "matching_decisions": matches,

            "changed_decisions": (
                len(relevant) - matches
            ),

            "agreement_percent": (

                matches / len(relevant) * 100

                if relevant else None
            )
        }

    return summary


# ==========================================
# 11. MAIN BENCHMARK
# ==========================================

def main(dry_run=False):

    benchmark_start = time.perf_counter()

    print("=" * 70)
    print("AMBIGUITY AND ROBUSTNESS BENCHMARK")
    print("=" * 70)

    pipeline = EvidencePipeline()

    temporal_analyzer = pipeline.temporal_analyzer

    records = []

    routing_previews = []

    preparation_checks = []

    # --------------------------------------
    # Build real-video evidence once
    # --------------------------------------

    scene_evidence = {}

    for scene_id in SCENE_THRESHOLDS:

        scene_evidence[scene_id] = pipeline.build(

            scene_id,

            TEST_INTENTS["single_person"]
        )

    # --------------------------------------
    # Initialize live provider
    # --------------------------------------

    provider = None

    if not dry_run:

        provider = OllamaProvider(
            model="qwen2.5:3b",
            temperature=0.1,
            context_length=4096,
            max_tokens=512,
            timeout=180,
            seed=42
        )

        if not provider.health_check():

            raise RuntimeError(
                "Ollama is not available."
            )

    # --------------------------------------
    # Prepare live experiments
    # --------------------------------------

    for scene_id, threshold in (
        SCENE_THRESHOLDS.items()
    ):

        evidence = scene_evidence[scene_id]

        baseline_router = DecisionRouter(
            min_score_margin=threshold
        )

        baseline_route = baseline_router.route(
            *get_inputs(evidence)
        )

        baseline_alternatives = {

            tuple(sorted(group))

            for group in baseline_route[
                "allowed_alternatives"
            ]
        }

        for variant in LIVE_VARIANTS:

            modified, router, perturbation_info = (
                prepare_variant(
                    evidence,
                    threshold,
                    variant
                )
            )

            route = router.route(
                *get_inputs(modified)
            )

            current_alternatives = {

                tuple(sorted(group))

                for group in route[
                    "allowed_alternatives"
                ]
            }

            test_id = (
                f"scene_{scene_id}_{variant}"
            )

            checks = {

                "baseline_requires_llm": (
                    baseline_route["llm_required"]
                ),

                "variant_requires_llm": (
                    route["llm_required"]
                ),

                "same_alternative_membership": (

                    current_alternatives
                    == baseline_alternatives
                ),

                "two_alternatives": (
                    len(current_alternatives) == 2
                )
            }

            if variant == "reversed_order":

                checks["order_reversed"] = (

                    route["allowed_alternatives"]

                    == list(reversed(
                        baseline_route[
                            "allowed_alternatives"
                        ]
                    ))
                )

            preparation_checks.append({

                "test_id": test_id,

                "checks": checks,

                "passed": all(checks.values())
            })

            routing_previews.append({

                "test_id": test_id,

                "scene_id": scene_id,

                "variant": variant,

                "threshold": threshold,

                "score_margin": modified["ranking"][
                    "top_two_score_margin"
                ],

                "alternatives": route[
                    "allowed_alternatives"
                ],

                "llm_required": route[
                    "llm_required"
                ],

                "perturbation": perturbation_info
            })

            print(
                f"\n{test_id}"
                f" | LLM: {route['llm_required']}"
                f" | Alternatives: "
                f"{route['allowed_alternatives']}"
            )

            if dry_run:

                continue

            if not all(checks.values()):

                raise RuntimeError(
                    f"Preparation failed: {test_id}"
                )

            record = execute_case(

                test_id=test_id,

                evidence=modified,

                router=router,

                provider=provider,

                temporal_analyzer=temporal_analyzer,

                expected_mode="live",

                variant=variant,

                perturbation_info=perturbation_info
            )

            records.append(record)

            result = record["result"]

            print(
                f"  Selected: "
                f"{result['selected_objects']}"
                f" | Status: "
                f"{result['decision_status']}"
                f" | Passed: {record['passed']}"
                f" | Time: "
                f"{record['wall_seconds']:.3f}s"
            )

    # --------------------------------------
    # Offline insufficient-evidence tests
    # --------------------------------------

    for scene_id in sorted(
        pipeline.scene_frame_counts
    ):

        evidence = pipeline.build(

            scene_id,

            TEST_INTENTS["specific_person"]
        )

        offline_provider = SimulatedProvider(
            mode="no_inference"
        )

        record = execute_case(

            test_id=f"scene_{scene_id}_insufficient",

            evidence=evidence,

            router=DecisionRouter(
                min_score_margin=0.50
            ),

            provider=offline_provider,

            temporal_analyzer=temporal_analyzer,

            expected_mode="insufficient_evidence",

            variant="insufficient_evidence"
        )

        record["checks"]["provider_not_invoked"] = (
            offline_provider.calls == 0
        )

        record["passed"] = all(
            record["checks"].values()
        )

        records.append(record)

        print(
            f"\n{record['test_id']}"
            f" | Passed: {record['passed']}"
        )

    # --------------------------------------
    # Simulated abstention and invalid choices
    # --------------------------------------

    for scene_id, threshold in (
        SCENE_THRESHOLDS.items()
    ):

        for mode in ("abstain", "invalid"):

            simulated_provider = SimulatedProvider(
                mode=mode
            )

            record = execute_case(

                test_id=f"scene_{scene_id}_{mode}",

                evidence=deepcopy(
                    scene_evidence[scene_id]
                ),

                router=DecisionRouter(
                    min_score_margin=threshold
                ),

                provider=simulated_provider,

                temporal_analyzer=temporal_analyzer,

                expected_mode=mode,

                variant=mode
            )

            record["checks"]["provider_called_once"] = (
                simulated_provider.calls == 1
            )

            record["passed"] = all(
                record["checks"].values()
            )

            records.append(record)

            print(
                f"\n{record['test_id']}"
                f" | Passed: {record['passed']}"
            )

    # --------------------------------------
    # Aggregate results
    # --------------------------------------

    live_records = [

        record

        for record in records

        if record["expected_mode"] == "live"
    ]

    offline_records = [

        record

        for record in records

        if record["expected_mode"] != "live"
    ]

    comparisons = compare_live_results(records)

    consistency = summarize_consistency(
        comparisons
    )

    preparation_passed = all(

        item["passed"]

        for item in preparation_checks
    )

    expected_experiments = (
        13 if dry_run else 28
    )

    total_checks = sum(

        len(record["checks"])

        for record in records
    )

    passed_checks = sum(

        sum(record["checks"].values())

        for record in records
    )

    actual_llm_calls = sum(

        record["result"]["llm_calls"]

        for record in live_records
    )

    simulated_calls = sum(

        record["result"]["llm_calls"]

        for record in offline_records
    )

    latencies = [

        record["result"]["timings"][
            "inference_time"
        ]

        for record in live_records

        if record["result"]["llm_calls"] > 0
    ]

    summary = {

        "benchmark_mode": (
            "dry_run" if dry_run else "live"
        ),

        "competitive_scenes": len(
            SCENE_THRESHOLDS
        ),

        "planned_live_experiments": len(
            routing_previews
        ),

        "preparation_cases": len(
            preparation_checks
        ),

        "passed_preparation_cases": sum(

            item["passed"]

            for item in preparation_checks
        ),

        "total_experiments": len(records),

        "passed_experiments": sum(

            record["passed"]

            for record in records
        ),

        "offline_experiments": len(
            offline_records
        ),

        "passed_offline_experiments": sum(

            record["passed"]

            for record in offline_records
        ),

        "live_experiments": len(live_records),

        "passed_live_experiments": sum(

            record["passed"]

            for record in live_records
        ),

        "total_individual_checks": total_checks,

        "passed_individual_checks": passed_checks,

        "actual_llm_calls": actual_llm_calls,

        "simulated_provider_calls": simulated_calls,

        "live_abstentions": sum(

            record["result"]["accepted"]

            and record["result"]["choice_id"]
            == ABSTAIN_ID

            for record in live_records
        ),

        "live_selected_decisions": sum(

            record["result"]["decision_status"]
            == "selected"

            for record in live_records
        ),

        "live_status_distribution": dict(

            Counter(

                record["result"]["decision_status"]

                for record in live_records
            )
        ),

        "top_rank_agreement_count": sum(

            record["result"]["selected_objects"]
            == [record["top_candidate"]]

            for record in live_records
        ),

        "total_prompt_tokens": sum(

            record["prompt_tokens"]

            for record in live_records
        ),

        "total_completion_tokens": sum(

            record["completion_tokens"]

            for record in live_records
        ),

        "average_inference_seconds": (

            statistics.mean(latencies)

            if latencies else None
        ),

        "median_inference_seconds": (

            statistics.median(latencies)

            if latencies else None
        ),

        "maximum_inference_seconds": (

            max(latencies)

            if latencies else None
        ),

        "new_vision_inference_calls": 0,

        "benchmark_passed": (

            preparation_passed

            and len(records) == expected_experiments

            and all(
                record["passed"]
                for record in records
            )

            and actual_llm_calls
            == (0 if dry_run else 15)

            and simulated_calls == 6
        ),

        "total_benchmark_seconds": (
            time.perf_counter() - benchmark_start
        )
    }

    report = {

        "summary": summary,

        "configuration": {

            "model": "qwen2.5:3b",

            "temperature": 0.1,

            "seed": 42,

            "scene_thresholds": SCENE_THRESHOLDS,

            "score_perturbation": PERTURBATION,

            "production_threshold": 0.05
        },

        "preparation_checks": preparation_checks,

        "routing_previews": routing_previews,

        "consistency_summary": consistency,

        "decision_comparisons": comparisons,

        "records": records,

        "limitations": [

            "Only three competitive scenes "
            "from one video are evaluated.",

            "Repeated inference uses a fixed seed.",

            "Score perturbations are synthetic "
            "overrides, not new vision observations.",

            "Feature contributions are not "
            "recomputed after score overrides.",

            "Alternative order reversal tests "
            "the router-to-reasoner interface; "
            "actual prompt order must be inspected "
            "before attributing positional bias.",

            "Simulated abstention tests response "
            "handling, not natural LLM abstention.",

            "Agreement with the top-ranked candidate "
            "does not establish ground-truth accuracy.",

            "Trajectory availability is checked "
            "after reasoning.",

            "Geometric and rendering feasibility "
            "remain unverified."
        ]
    }

    output_path = (
        DRY_RUN_PATH if dry_run else OUTPUT_PATH
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open(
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
        summary,
        indent=4
    ))

    print("\nDecision consistency:")

    print(json.dumps(
        consistency,
        indent=4
    ))

    print(f"\nReport saved: {output_path}")

    if not summary["benchmark_passed"]:

        raise SystemExit(1)

    return report


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run preparation and offline tests only."
    )

    args = parser.parse_args()

    main(dry_run=args.dry_run)