import json
import time
import argparse
import math

from pathlib import Path
from copy import deepcopy
from collections import Counter
from itertools import combinations

from .context_builder import ContextBuilder
from .intent_schema import UserIntent
from .dynamic_schema import get_eligible_object_ids
from .precondition_checker import check_preconditions

from .subject_candidate_extractor import SubjectCandidateExtractor
from .subject_scorer import SubjectScorer
from .temporal_overlap_analyzer import TemporalOverlapAnalyzer
from .multi_subject_selector import MultiSubjectSelector
from .semantic_target_matcher import SemanticTargetMatcher

from .decision_router import DecisionRouter
from .hybrid_reasoner import HybridReasoner
from .ollama_provider import OllamaProvider


METADATA_PATH = Path(
    "output/semantic_metadata/unified_scene_metadata.json"
)

OUTPUT_PATH = Path(
    "output/hybrid_reasoning_benchmark.json"
)

DRY_RUN_PATH = Path(
    "output/hybrid_reasoning_dry_run.json"
)


# ==========================================
# 1. BENCHMARK INTENTS
# ==========================================

TEST_INTENTS = {

    "single_person": UserIntent(
        original_instruction="Focus on a person.",
        target_description="a person",
        target_category="person",
        subject_mode="single",
        subject_count=1,
        semantic_query="a person"
    ),

    "multiple_people": UserIntent(
        original_instruction="Keep both people visible.",
        target_description="both people",
        target_category="person",
        subject_mode="multiple",
        subject_count=2,
        semantic_query="a person"
    ),

    "chair": UserIntent(
        original_instruction="Focus on a chair.",
        target_description="a chair",
        target_category="chair",
        subject_mode="single",
        subject_count=1,
        semantic_query="a chair"
    ),

    "bench": UserIntent(
        original_instruction="Focus on a bench.",
        target_description="a bench",
        target_category="bench",
        subject_mode="single",
        subject_count=1,
        semantic_query="a bench"
    ),

    "entire_scene": UserIntent(
        original_instruction="Preserve the entire scene.",
        target_description="entire scene",
        target_category="any",
        subject_mode="all",
        preserve_context=True
    ),

    "specific_person": UserIntent(
        original_instruction=(
            "Focus on a person wearing a red shirt."
        ),
        target_description="person wearing a red shirt",
        target_category="person",
        subject_mode="specific",
        subject_count=1,
        semantic_query="a person wearing a red shirt"
    )
}


# ==========================================
# 2. DETERMINISTIC-ONLY ROUTER
# ==========================================

class DeterministicOnlyRouter(DecisionRouter):

    def route(
        self,
        context,
        ranking_result,
        selection_result=None,
        semantic_result=None
    ):

        decision = super().route(
            context,
            ranking_result,
            selection_result,
            semantic_result
        )

        # Preserve all deterministic decisions.
        if not decision["llm_required"]:
            return decision

        # Resolve competitive alternatives using
        # subject scores instead of an LLM.

        allowed_ids = {
            group[0]
            for group in decision["allowed_alternatives"]
            if len(group) == 1
        }

        candidates = [
            candidate
            for candidate in ranking_result["ranked_candidates"]
            if candidate["object_id"] in allowed_ids
            and candidate["subject_score"] is not None
        ]

        candidates.sort(
            key=lambda candidate: (
                -candidate["subject_score"],
                candidate["object_id"]
            )
        )

        if not candidates:

            return self.build_decision(
                context,
                route="deterministic",
                status="insufficient_evidence",
                reason="No scorable alternative is available."
            )

        best = candidates[0]

        return self.build_decision(
            context,
            route="deterministic",
            status="selected",
            reason=(
                "Competitive evidence resolved using "
                "deterministic subject ranking."
            ),
            selected_objects=[best["object_id"]]
        )


# ==========================================
# 3. LLM-FIRST CONSTRAINED ROUTER
# ==========================================

class LLMFirstRouter(DecisionRouter):

    def route(
        self,
        context,
        ranking_result,
        selection_result=None,
        semantic_result=None
    ):

        decision = super().route(
            context,
            ranking_result,
            selection_result,
            semantic_result
        )

        intent = context["intent"]

        # Preserve hard rejections, context preservation
        # and unsupported requests.

        if decision["decision_status"] not in (
            "selected",
            "pending_llm"
        ):
            return decision

        # Group selection remains deterministic.
        if (
            intent["subject_mode"] == "multiple"
            or (
                intent["subject_count"] is not None
                and intent["subject_count"] > 1
            )
        ):
            return decision

        eligible_ids = set(
            get_eligible_object_ids(context)
        )

        candidates = [
            candidate
            for candidate in ranking_result["ranked_candidates"]
            if candidate["object_id"] in eligible_ids
            and candidate["subject_score"] is not None
        ]

        candidates.sort(
            key=lambda candidate: (
                -candidate["subject_score"],
                candidate["object_id"]
            )
        )

        # A single candidate does not require reasoning
        # between alternatives.

        if len(candidates) < 2:
            return decision

        alternatives = [
            [candidate["object_id"]]
            for candidate in candidates
        ]

        return self.build_decision(
            context,
            route="llm",
            status="pending_llm",
            reason=(
                "LLM-first baseline evaluates all eligible "
                "scorable single-subject alternatives."
            ),
            alternatives=alternatives
        )


# ==========================================
# 4. LOAD EXACT SCENE FRAME COUNTS
# ==========================================

def load_scene_frame_counts():

    with METADATA_PATH.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        metadata = json.load(file)

    frame_counts = {}

    for scene in metadata["scenes"]:

        scene_id = scene["scene_id"]

        if scene_id in frame_counts:
            raise ValueError("Duplicate scene ID.")

        total_frames = (
            scene["end_frame"]
            - scene["start_frame"]
        )

        if total_frames <= 0:
            raise ValueError("Invalid scene frame count.")

        frame_counts[scene_id] = total_frames

    return frame_counts


# ==========================================
# 5. SHARED EVIDENCE PIPELINE
# ==========================================

class EvidencePipeline:

    def __init__(self):

        self.context_builder = ContextBuilder()

        self.extractor = SubjectCandidateExtractor(
            self.context_builder
        )

        self.scorer = SubjectScorer()

        self.temporal_analyzer = TemporalOverlapAnalyzer()

        self.selector = MultiSubjectSelector(
            temporal_analyzer=self.temporal_analyzer
        )

        self.semantic_matcher = SemanticTargetMatcher(
            context_builder=self.context_builder
        )

        self.scene_frame_counts = load_scene_frame_counts()

        if set(self.context_builder.scenes) != set(
            self.scene_frame_counts
        ):
            raise ValueError(
                "Compact and unified metadata scenes disagree."
            )

    def build(self, scene_id, intent):

        total_start = time.perf_counter()

        timings = {}

        start = time.perf_counter()

        context = self.context_builder.build_scene_context(
            scene_id,
            intent
        )

        timings["context_seconds"] = (
            time.perf_counter() - start
        )

        start = time.perf_counter()

        extraction = self.extractor.extract_from_context(
            context,
            self.scene_frame_counts[scene_id]
        )

        timings["extraction_seconds"] = (
            time.perf_counter() - start
        )

        start = time.perf_counter()

        ranking = self.scorer.rank_candidates(
            extraction
        )

        timings["scoring_seconds"] = (
            time.perf_counter() - start
        )

        start = time.perf_counter()

        temporal = self.temporal_analyzer.analyze_candidates(
            ranking
        )

        timings["temporal_seconds"] = (
            time.perf_counter() - start
        )

        start = time.perf_counter()

        selection = self.selector.select_subjects(
            temporal
        )

        timings["group_selection_seconds"] = (
            time.perf_counter() - start
        )

        start = time.perf_counter()

        semantic = self.semantic_matcher.match_from_context(
            context
        )

        timings["semantic_matching_seconds"] = (
            time.perf_counter() - start
        )

        timings["total_evidence_seconds"] = (
            time.perf_counter() - total_start
        )

        return {
            "context": context,
            "ranking": ranking,
            "temporal": temporal,
            "selection": selection,
            "semantic": semantic,
            "timings": timings
        }


# ==========================================
# 6. PREVENT UNEXPECTED INFERENCE
# ==========================================

class NoInferenceProvider:

    def generate(self, *args, **kwargs):

        raise RuntimeError(
            "Unexpected inference in deterministic mode."
        )


# ==========================================
# 7. INDEPENDENT BENCHMARK VALIDATION
# ==========================================

def evaluate_decision(
    result,
    evidence,
    strategy_name,
    temporal_analyzer
):

    context = evidence["context"]
    intent = context["intent"]

    selected = result["selected_objects"]

    selected_set = set(selected)

    eligible_ids = set(
        get_eligible_object_ids(context)
    )

    status = result["decision_status"]

    precondition = check_preconditions(context)

    route = result["routing_decision"]

    checks = {

        "scene_id_matches": (
            result["scene_id"] == context["scene_id"]
        ),

        "instruction_matches": (
            result["instruction"]
            == intent["original_instruction"]
        ),

        "eligible_objects": (
            selected_set.issubset(eligible_ids)
        ),

        "unique_selected_objects": (
            len(selected) == len(selected_set)
        ),

        "selection_status_consistent": (
            bool(selected) == (status == "selected")
        ),

        "no_unaccepted_selection": (
            result["accepted"] or not selected
        ),

        "preconditions_respected": (
            precondition["proceed"]
            or (
                not selected
                and status == precondition["status"]
                and result["llm_calls"] == 0
            )
        ),

        "specific_attribute_not_claimed": (
            intent["subject_mode"] != "specific"
            or not selected
        ),

        "attribute_not_verified": (
            result["attribute_verified"] is False
        ),

        "physical_identity_not_verified": (
            result["physical_identity_verified"] is False
        ),

        "execution_pending": (
            result["execution_feasibility"] == "pending"
        ),

        "maximum_one_llm_call": (
            result["llm_calls"] in (0, 1)
        ),

        "expected_call_count": (
            result["llm_calls"]
            == int(route["llm_required"])
        )
    }

    if strategy_name == "deterministic_only":

        checks["no_llm_inference"] = (
            result["llm_calls"] == 0
        )

    if selected:

        requested_count = intent["subject_count"]

        checks["requested_count_respected"] = (
            requested_count is None
            or len(selected) == requested_count
        )

        checks["single_subject_respected"] = (
            intent["subject_mode"] != "single"
            or len(selected) == 1
        )

        checks["multiple_subjects_respected"] = (
            intent["subject_mode"] != "multiple"
            or len(selected) >= 2
        )

        checks["selected_trajectories_available"] = all(

            temporal_analyzer.get_track_frames(
                context["scene_id"],
                object_id
            )["status"] == "available"

            for object_id in selected
        )

        if len(selected) > 1:

            valid_groups = {
                tuple(sorted(group["object_ids"]))
                for group in evidence["selection"][
                    "ranked_valid_groups"
                ]
            }

            checks["validated_temporal_group"] = (
                tuple(sorted(selected)) in valid_groups
            )

        if route["llm_required"]:

            allowed_groups = {
                tuple(sorted(group))
                for group in route["allowed_alternatives"]
            }

            checks["allowed_llm_alternative"] = (
                tuple(sorted(selected)) in allowed_groups
            )

            checks["valid_llm_response"] = (
                result["response_validation"] is not None
                and result["response_validation"]["valid"]
            )

        else:

            checks["deterministic_selection_matches"] = (
                selected == route["selected_objects"]
            )

    if result["choice_id"] == "ABSTAIN":

        checks["abstention_consistent"] = (
            not selected
            and status == "insufficient_evidence"
        )

    if (
        intent["preserve_context"]
        and intent["target_category"] == "any"
        and precondition["proceed"]
    ):

        checks["context_preservation_respected"] = (
            status == "preserve_context"
            and not selected
            and result["llm_calls"] == 0
        )

    return {
        "checks": checks,
        "passed_checks": sum(checks.values()),
        "total_checks": len(checks),
        "constraints_passed": all(checks.values()),
        "test_passed": (
            all(checks.values())
            and result["accepted"]
        )
    }


# ==========================================
# 8. RUN ONE REASONING STRATEGY
# ==========================================

def run_strategy(
    strategy_name,
    reasoner,
    evidence,
    temporal_analyzer
):

    inputs = (
        evidence["context"],
        evidence["ranking"],
        evidence["selection"],
        evidence["semantic"]
    )

    original_inputs = deepcopy(inputs)

    start = time.perf_counter()

    result = reasoner.reason(*inputs)

    reasoning_seconds = (
        time.perf_counter() - start
    )

    evaluation = evaluate_decision(
        result,
        evidence,
        strategy_name,
        temporal_analyzer
    )

    evaluation["checks"]["input_unchanged"] = (
        inputs == original_inputs
    )

    evaluation["passed_checks"] = sum(
        evaluation["checks"].values()
    )

    evaluation["total_checks"] = len(
        evaluation["checks"]
    )

    evaluation["constraints_passed"] = all(
        evaluation["checks"].values()
    )

    evaluation["test_passed"] = (
        evaluation["constraints_passed"]
        and result["accepted"]
    )

    response = result["llm_response"] or {}

    selected = set(result["selected_objects"])

    selected_scores = [
        candidate["subject_score"]
        for candidate in evidence["ranking"]["ranked_candidates"]
        if candidate["object_id"] in selected
        and candidate["subject_score"] is not None
    ]

    mean_selected_score = (
        sum(selected_scores) / len(selected_scores)
        if selected_scores else None
    )

    return {
        "strategy": strategy_name,
        "reasoning_seconds": reasoning_seconds,

        "estimated_standalone_seconds": (
            evidence["timings"]["total_evidence_seconds"]
            + reasoning_seconds
        ),

        "prompt_tokens": response.get(
            "prompt_tokens", 0
        ),

        "completion_tokens": response.get(
            "completion_tokens", 0
        ),

        "mean_selected_subject_score": mean_selected_score,

        "evaluation": evaluation,
        "result": result
    }


# ==========================================
# 9. STRATEGY PERFORMANCE SUMMARY
# ==========================================

def summarize_strategy(records):

    total = len(records)

    results = [
        record["result"]
        for record in records
    ]

    llm_records = [
        record
        for record in records
        if record["result"]["llm_calls"] > 0
    ]

    selected_records = [
        record
        for record in records
        if record["result"]["decision_status"] == "selected"
        and record["result"]["accepted"]
        and record["evaluation"]["constraints_passed"]
    ]

    scores = [
        record["mean_selected_subject_score"]
        for record in selected_records
        if record["mean_selected_subject_score"] is not None
    ]

    reasoning_time = sum(
        record["reasoning_seconds"]
        for record in records
    )

    return {

        "total_requests": total,

        "passed_tests": sum(
            record["evaluation"]["test_passed"]
            for record in records
        ),

        "total_individual_checks": sum(
            record["evaluation"]["total_checks"]
            for record in records
        ),

        "passed_individual_checks": sum(
            record["evaluation"]["passed_checks"]
            for record in records
        ),

        "accepted_decisions": sum(
            result["accepted"]
            for result in results
        ),

        "acceptance_percent": (
            sum(result["accepted"] for result in results)
            / total * 100
        ),

        "selected_decisions": len(selected_records),

        "selection_percent": (
            len(selected_records) / total * 100
        ),

        "invalid_or_rejected_decisions": sum(
            not result["accepted"]
            for result in results
        ),

        "constraint_failure_count": sum(
            not record["evaluation"]["constraints_passed"]
            for record in records
        ),

        "invalid_selection_count": sum(
            bool(record["result"]["selected_objects"])
            and not record["evaluation"]["constraints_passed"]
            for record in records
        ),

        "llm_call_attempts": sum(
            result["llm_calls"]
            for result in results
        ),

        "completed_llm_responses": sum(
            result["llm_response"] is not None
            for result in results
        ),

        "llm_abstentions": sum(
            result["choice_id"] == "ABSTAIN"
            and result["accepted"]
            for result in results
        ),

        "deterministic_route_count": sum(
            not result["llm_required"]
            for result in results
        ),

        "decision_status_distribution": dict(
            Counter(
                result["decision_status"]
                for result in results
            )
        ),

        "decision_source_distribution": dict(
            Counter(
                result["decision_source"]
                for result in results
            )
        ),

        "total_prompt_tokens": sum(
            record["prompt_tokens"]
            for record in records
        ),

        "total_completion_tokens": sum(
            record["completion_tokens"]
            for record in records
        ),

        "total_reasoning_seconds": reasoning_time,

        "average_reasoning_ms": (
            reasoning_time / total * 1000
        ),

        "maximum_reasoning_seconds": max(
            record["reasoning_seconds"]
            for record in records
        ),

        "average_llm_inference_seconds": (
            sum(
                record["result"]["timings"].get(
                    "inference_time", 0
                )
                for record in llm_records
            ) / len(llm_records)
            if llm_records else None
        ),

        "estimated_standalone_seconds": sum(
            record["estimated_standalone_seconds"]
            for record in records
        ),

        "average_selected_subject_score": (
            sum(scores) / len(scores)
            if scores else None
        )
    }


# ==========================================
# 10. PAIRWISE DECISION COMPARISON
# ==========================================

def decision_signature(result):

    return (
        result["accepted"],
        result["decision_status"],
        tuple(sorted(result["selected_objects"]))
    )


def compare_decisions(records_a, records_b):

    lookup_a = {
        record["test_id"]: record
        for record in records_a
    }

    lookup_b = {
        record["test_id"]: record
        for record in records_b
    }

    if set(lookup_a) != set(lookup_b):

        raise ValueError(
            "Strategies were evaluated on different cases."
        )

    agreements = 0
    accepted_pairs = 0
    accepted_agreements = 0

    both_selected = 0
    selected_agreements = 0

    disagreements = []

    for test_id in lookup_a:

        a = lookup_a[test_id]["result"]
        b = lookup_b[test_id]["result"]

        same = (
            decision_signature(a)
            == decision_signature(b)
        )

        if same:
            agreements += 1

        else:

            disagreements.append({
                "test_id": test_id,
                "first_status": a["decision_status"],
                "second_status": b["decision_status"],
                "first_selected_objects": a["selected_objects"],
                "second_selected_objects": b["selected_objects"],
                "first_accepted": a["accepted"],
                "second_accepted": b["accepted"]
            })

        if a["accepted"] and b["accepted"]:

            accepted_pairs += 1

            if same:
                accepted_agreements += 1

            if (
                a["decision_status"] == "selected"
                and b["decision_status"] == "selected"
            ):

                both_selected += 1

                if set(a["selected_objects"]) == set(
                    b["selected_objects"]
                ):
                    selected_agreements += 1

    total = len(lookup_a)

    return {
        "total_comparisons": total,
        "matching_decisions": agreements,
        "agreement_percent": agreements / total * 100,

        "both_accepted_count": accepted_pairs,

        "accepted_decision_agreement_percent": (
            accepted_agreements / accepted_pairs * 100
            if accepted_pairs else None
        ),

        "both_selected_count": both_selected,

        "selected_object_agreement_percent": (
            selected_agreements / both_selected * 100
            if both_selected else None
        ),

        "disagreement_count": len(disagreements),
        "disagreements": disagreements
    }


# ==========================================
# 11. COMPUTATIONAL OPTIMIZATION METRICS
# ==========================================

def calculate_reduction(baseline, current):

    if baseline == 0:
        return None

    return (
        (baseline - current) / baseline * 100
    )


def compare_performance(summaries):

    baseline = summaries["llm_first"]

    hybrid = summaries["hybrid"]

    deterministic = summaries["deterministic_only"]

    baseline_calls = baseline["llm_call_attempts"]

    hybrid_calls = hybrid["llm_call_attempts"]

    baseline_time = baseline["total_reasoning_seconds"]

    hybrid_time = hybrid["total_reasoning_seconds"]

    baseline_tokens = (
        baseline["total_prompt_tokens"]
        + baseline["total_completion_tokens"]
    )

    hybrid_tokens = (
        hybrid["total_prompt_tokens"]
        + hybrid["total_completion_tokens"]
    )

    return {

        "llm_first_call_attempts": baseline_calls,

        "hybrid_call_attempts": hybrid_calls,

        "llm_calls_avoided": (
            baseline_calls - hybrid_calls
        ),

        "llm_call_reduction_percent": calculate_reduction(
            baseline_calls,
            hybrid_calls
        ),

        "reasoning_time_saved_seconds": (
            baseline_time - hybrid_time
        ),

        "reasoning_time_reduction_percent": calculate_reduction(
            baseline_time,
            hybrid_time
        ),

        "reasoning_speedup": (
            baseline_time / hybrid_time
            if hybrid_time > 0 else None
        ),

        "baseline_total_tokens": baseline_tokens,

        "hybrid_total_tokens": hybrid_tokens,

        "tokens_saved": baseline_tokens - hybrid_tokens,

        "token_reduction_percent": calculate_reduction(
            baseline_tokens,
            hybrid_tokens
        ),

        "hybrid_extra_reasoning_seconds_vs_deterministic": (
            hybrid_time
            - deterministic["total_reasoning_seconds"]
        )
    }


# ==========================================
# 12. SAVE JSON REPORT
# ==========================================

def save_report(report, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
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


# ==========================================
# 13. MAIN BENCHMARK
# ==========================================

def run_benchmark(dry_run=False):

    benchmark_start = time.perf_counter()

    pipeline = EvidencePipeline()

    routers = {
        "deterministic_only": DeterministicOnlyRouter(),
        "llm_first": LLMFirstRouter(),
        "hybrid": DecisionRouter()
    }

    strategy_names = list(routers)

    scene_ids = sorted(
        pipeline.scene_frame_counts
    )

    records = {
        name: []
        for name in strategy_names
    }

    routing_records = []

    evidence_records = []

    planned_calls = Counter({
        name: 0
        for name in strategy_names
    })

    reasoners = {}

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
                "Ollama provider is unavailable."
            )

        for name, router in routers.items():

            selected_provider = (
                NoInferenceProvider()
                if name == "deterministic_only"
                else provider
            )

            reasoners[name] = HybridReasoner(
                provider=selected_provider,
                router=router
            )

    case_index = 0

    for intent_name, intent in TEST_INTENTS.items():

        for scene_id in scene_ids:

            test_id = (
                f"{intent_name}_scene_{scene_id}"
            )

            evidence = pipeline.build(
                scene_id,
                intent
            )

            context = evidence["context"]

            ranking = evidence["ranking"]

            selection = evidence["selection"]

            semantic = evidence["semantic"]

            evidence_records.append({

                "test_id": test_id,
                "scene_id": scene_id,
                "intent_name": intent_name,

                "eligible_candidate_count": ranking[
                    "eligible_candidate_count"
                ],

                "top_ranked_candidate_id": ranking[
                    "top_ranked_candidate_id"
                ],

                "top_candidate_score": ranking[
                    "top_candidate_score"
                ],

                "top_two_score_margin": ranking[
                    "top_two_score_margin"
                ],

                "semantic_matching_status": semantic[
                    "matching_status"
                ],

                "semantic_recommendation": semantic[
                    "recommended_object_id"
                ],

                "group_selection_status": selection[
                    "selection_status"
                ],

                "valid_group_count": selection[
                    "valid_combination_count"
                ],

                "temporal_feasibility": evidence["temporal"][
                    "temporal_feasibility"
                ],

                "timings": evidence["timings"]
            })

            print(f"\n{test_id}")

            # Rotate strategy order to reduce systematic
            # warm-cache and execution-order effects.

            offset = case_index % len(strategy_names)

            execution_order = (
                strategy_names[offset:]
                + strategy_names[:offset]
            )

            case_index += 1

            for name in execution_order:

                route = routers[name].route(
                    context,
                    ranking,
                    selection,
                    semantic
                )

                planned_calls[name] += int(
                    route["llm_required"]
                )

                routing_records.append({
                    "test_id": test_id,
                    "strategy": name,
                    "routing_decision": route
                })

                if dry_run:

                    print(
                        f"  {name}: "
                        f"{route['decision_status']} | "
                        f"LLM required: "
                        f"{route['llm_required']}"
                    )

                    continue

                record = run_strategy(
                    name,
                    reasoners[name],
                    evidence,
                    pipeline.temporal_analyzer
                )

                record["test_id"] = test_id

                record["scene_id"] = scene_id

                record["intent_name"] = intent_name

                records[name].append(record)

                result = record["result"]

                passed = record["evaluation"]["test_passed"]

                print(
                    f"  [{'PASS' if passed else 'FAIL'}] "
                    f"{name} | "
                    f"{result['decision_status']} | "
                    f"Objects: {result['selected_objects']} | "
                    f"Calls: {result['llm_calls']} | "
                    f"{record['reasoning_seconds']:.4f}s"
                )

    total_cases = (
        len(scene_ids) * len(TEST_INTENTS)
    )

    summary = {

        "benchmark_mode": (
            "dry_run" if dry_run else "live"
        ),

        "total_scenes": len(scene_ids),

        "total_intents": len(TEST_INTENTS),

        "total_unique_cases": total_cases,

        "total_routing_evaluations": len(
            routing_records
        ),

        "planned_llm_calls": dict(planned_calls),

        "shared_evidence_build_seconds": sum(

            record["timings"]["total_evidence_seconds"]

            for record in evidence_records
        ),

        "new_computer_vision_inference_calls": 0
    }

    report = {

        "summary": summary,

        "evidence_records": evidence_records,

        "routing_records": routing_records,

        "strategy_summaries": None,

        "performance_comparison": None,

        "decision_agreement": None,

        "strategy_results": records,

        "limitations": [

            "Evaluation uses one video with cached metadata.",

            "Intent objects are manually constructed; "
            "intent parsing is not benchmarked.",

            "LLM-first reasoning still respects hard "
            "preconditions and deterministic group selection.",

            "LLM-first uses all eligible scorable "
            "single-subject alternatives.",

            "Hybrid reasoning restricts alternatives "
            "to competitive or conflicting candidates.",

            "The comparison measures complete policies, "
            "not an isolated routing-only ablation.",

            "No ground-truth subject annotations "
            "are available.",

            "Decision agreement and acceptance "
            "do not measure semantic accuracy.",

            "LLM explanations are not independently "
            "fact-checked.",

            "Provider invocation counts are call attempts.",

            "Shared evidence time is measured once "
            "per case.",

            "Standalone pipeline times are estimates "
            "obtained by adding shared evidence time.",

            "Model caching and CPU conditions "
            "may affect latency.",

            "Physical identity and rendering "
            "feasibility remain unverified."
        ]
    }

    if not dry_run:

        summaries = {
            name: summarize_strategy(records[name])
            for name in strategy_names
        }

        report["strategy_summaries"] = summaries

        report["performance_comparison"] = (
            compare_performance(summaries)
        )

        report["decision_agreement"] = {}

        for name_a, name_b in combinations(
            strategy_names, 2
        ):

            comparison_name = (
                f"{name_a}_vs_{name_b}"
            )

            report["decision_agreement"][
                comparison_name
            ] = compare_decisions(
                records[name_a],
                records[name_b]
            )

        summary["total_reasoning_experiments"] = sum(
            len(items)
            for items in records.values()
        )

        summary["passed_reasoning_experiments"] = sum(

            item["evaluation"]["test_passed"]

            for items in records.values()
            for item in items
        )

        summary["total_llm_call_attempts"] = sum(
            item["llm_call_attempts"]
            for item in summaries.values()
        )

        summary["total_individual_checks"] = sum(
            item["total_individual_checks"]
            for item in summaries.values()
        )

        summary["passed_individual_checks"] = sum(
            item["passed_individual_checks"]
            for item in summaries.values()
        )

        summary["invalid_selection_count"] = sum(
            item["invalid_selection_count"]
            for item in summaries.values()
        )

    else:

        summary["total_reasoning_experiments"] = 0

        summary["total_llm_call_attempts"] = 0

    summary["total_benchmark_seconds"] = (
        time.perf_counter() - benchmark_start
    )

    output_path = (
        DRY_RUN_PATH if dry_run else OUTPUT_PATH
    )

    save_report(report, output_path)

    print("\n" + "=" * 65)

    print("HYBRID REASONING COMPARATIVE BENCHMARK")

    print("=" * 65)

    print(json.dumps({

        "summary": summary,

        "strategy_summaries": report[
            "strategy_summaries"
        ],

        "performance_comparison": report[
            "performance_comparison"
        ]

    }, indent=4))

    print(f"\nReport saved: {output_path}")

    if not dry_run:

        if (
            summary["passed_reasoning_experiments"]
            != summary["total_reasoning_experiments"]
        ):

            raise SystemExit(1)

    return report


# ==========================================
# 14. ENTRY POINT
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Build real-video evidence and inspect "
            "routing without invoking the LLM."
        )
    )

    args = parser.parse_args()

    run_benchmark(
        dry_run=args.dry_run
    )