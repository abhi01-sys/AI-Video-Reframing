
import json
import time

from pathlib import Path
from collections import Counter

from .context_builder import ContextBuilder
from .intent_schema import UserIntent
from .subject_candidate_extractor import (
    SubjectCandidateExtractor
)

METADATA_PATH = Path(
    "output/semantic_metadata/unified_scene_metadata.json"
)

OUTPUT_PATH = Path(
    "output/candidate_extraction_test.json"
)

# ==================================================
# 1. TEST INTENT CREATION
# ==================================================

def make_intent(
    instruction,
    category,
    mode,
    count=None,
    query=None,
    **kwargs
):

    return UserIntent(

        original_instruction=instruction,

        target_description=instruction,

        target_category=category,

        subject_mode=mode,

        subject_count=count,

        semantic_query=query,

        **kwargs
    )

TEST_INTENTS = {

    "single_person": make_intent(
        "Focus on a person.",
        "person",
        "single",
        1,
        "a person"
    ),

    "multiple_people": make_intent(
        "Keep both people visible.",
        "person",
        "multiple",
        2,
        "a person"
    ),

    "chair": make_intent(
        "Focus on a chair.",
        "chair",
        "single",
        1,
        "a chair"
    ),

    "bench": make_intent(
        "Focus on a bench.",
        "bench",
        "single",
        1,
        "a bench"
    ),

    "entire_scene": make_intent(
        "Preserve the entire scene.",
        "any",
        "all",
        preserve_context=True
    ),

    "specific_person": make_intent(
        "Focus on a person wearing a red shirt.",
        "person",
        "specific",
        1,
        "a person wearing a red shirt"
    )
}

# ==================================================
# 2. INDEPENDENT EXPECTED CANDIDATES
# ==================================================

PERSON_IDS = {

    1: ["S1_ID2", "S1_ID1"],

    2: ["S2_ID1"],

    3: ["S3_ID1"],

    4: ["S4_ID1"],

    5: ["S5_ID1", "S5_ID5", "S5_ID2"],

    6: ["S6_ID1"],

    7: ["S7_ID2", "S7_ID3", "S7_ID1"]
}

BENCH_IDS = {

    1: [],
    2: [],
    3: [],
    4: [],
    5: ["S5_ID3"],
    6: [],
    7: []
}

ALL_IDS = {

    1: ["S1_ID2", "S1_ID1"],

    2: ["S2_ID1", "S2_ID2"],

    3: ["S3_ID1"],

    4: ["S4_ID1", "S4_ID2"],

    5: [
        "S5_ID1",
        "S5_ID5",
        "S5_ID3",
        "S5_ID2"
    ],

    6: ["S6_ID1", "S6_ID2"],

    7: ["S7_ID2", "S7_ID3", "S7_ID1"]
}

def get_expected_ids(intent_name, scene_id):

    if intent_name in {
        "single_person",
        "multiple_people",
        "specific_person"
    }:

        return PERSON_IDS[scene_id]

    if intent_name == "chair":

        return []

    if intent_name == "bench":

        return BENCH_IDS[scene_id]

    if intent_name == "entire_scene":

        return ALL_IDS[scene_id]

    raise ValueError(
        f"Unknown test intent: {intent_name}"
    )

# ==================================================
# 3. LOAD EXACT SCENE BOUNDARIES
# ==================================================

def load_scene_frames():

    with METADATA_PATH.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        metadata = json.load(file)

    scene_frames = {}

    for scene in metadata["scenes"]:

        scene_id = scene["scene_id"]

        frame_count = (
            scene["end_frame"]
            - scene["start_frame"]
        )

        if frame_count <= 0:

            raise ValueError(
                f"Invalid scene boundaries: {scene_id}"
            )

        scene_frames[scene_id] = frame_count

    return scene_frames

# ==================================================
# 4. VALIDATE EXTRACTION RESULTS
# ==================================================

def evaluate_result(
    result,
    expected_ids,
    intent_name
):

    candidates = result["candidates"]

    actual_ids = [
        candidate["object_id"]
        for candidate in candidates
    ]

    excluded_ids = [
        obj["object_id"]
        for obj in result["excluded_objects"]
    ]

    checks = {

        "expected_candidates_match": (
            set(actual_ids) == set(expected_ids)
        ),

        "candidate_count_correct": (
            result["eligible_candidate_count"]
            == len(expected_ids)
        ),

        "no_duplicate_candidates": (
            len(actual_ids) == len(set(actual_ids))
        ),

        "candidate_exclusion_disjoint": (
            not set(actual_ids).intersection(excluded_ids)
        ),

        "all_candidates_match_category": all(
            candidate["category_match"]
            for candidate in candidates
        ),

        "all_candidates_are_persistent": all(
            candidate["persistent_track"]
            for candidate in candidates
        ),

        "tracking_coverage_valid": all(
            0 <= candidate["tracking_coverage_percent"] <= 100
            for candidate in candidates
        ),

        "object_accounting_consistent": (
            result["eligible_candidate_count"]
            + result["excluded_object_count"]
            == result["total_persistent_objects"]
        ),

        "exclusion_reasons_available": all(
            obj["reasons"]
            for obj in result["excluded_objects"]
        ),

        "no_subject_prematurely_selected": all(
            candidate["selection_status"] == "not_selected"
            for candidate in candidates
        ),

        "missing_semantic_evidence_preserved": all(
            candidate["semantic_similarity"] is not None
            or "semantic_evidence_unavailable"
                in candidate["evidence_flags"]
            or intent_name == "entire_scene"
            for candidate in candidates
        ),

        "untracked_observations_not_promoted": (
            not set(actual_ids).intersection(
                obj["object_id"]
                for obj in result["untracked_observations"]
            )
        )
    }

    if intent_name == "specific_person":

        checks["unverified_attribute_not_confirmed"] = (
            result["attribute_verified"] is False
            and all(
                "specific_attribute_unverified"
                in candidate["evidence_flags"]
                for candidate in candidates
            )
            and result["precondition"]["proceed"] is False
        )

    return {

        "expected_candidate_ids":
            expected_ids,

        "actual_candidate_ids":
            actual_ids,

        "total_checks":
            len(checks),

        "passed_checks":
            sum(checks.values()),

        "test_passed":
            all(checks.values()),

        "checks":
            checks
    }

# ==================================================
# 5. BENCHMARK EXECUTION
# ==================================================

def run_benchmark():

    start = time.perf_counter()

    builder = ContextBuilder()

    extractor = SubjectCandidateExtractor(builder)

    scene_frames = load_scene_frames()

    results = []

    evidence_flags = Counter()
    exclusion_reasons = Counter()
    target_statuses = Counter()

    total_candidates = 0
    total_excluded = 0
    total_objects = 0

    total_checks = 0
    passed_checks = 0

    extraction_times = []
    context_times = []

    total_empty_candidate_sets = 0
    precondition_blocked = 0

    intent_summary = {}

    for intent_name, intent in TEST_INTENTS.items():

        intent_summary[intent_name] = {

            "total_tests": 0,

            "passed_tests": 0,

            "total_candidates": 0,

            "empty_candidate_sets": 0
        }

        for scene_id, frame_count in sorted(
            scene_frames.items()
        ):

            # Context construction timing
            context_start = time.perf_counter()

            context = builder.build_scene_context(
                scene_id,
                intent
            )

            context_time = (
                time.perf_counter() - context_start
            )

            context_times.append(context_time)

            # Candidate extraction timing
            extraction_start = time.perf_counter()

            result = extractor.extract_from_context(
                context,
                frame_count
            )

            extraction_time = (
                time.perf_counter() - extraction_start
            )

            extraction_times.append(extraction_time)

            # Compare against independent expectations
            expected_ids = get_expected_ids(
                intent_name,
                scene_id
            )

            evaluation = evaluate_result(
                result,
                expected_ids,
                intent_name
            )

            total_checks += evaluation["total_checks"]

            passed_checks += evaluation["passed_checks"]

            total_candidates += result[
                "eligible_candidate_count"
            ]

            total_excluded += result[
                "excluded_object_count"
            ]

            total_objects += result[
                "total_persistent_objects"
            ]

            target_statuses[
                result["target_evidence_status"]
            ] += 1

            if not result["candidates"]:

                total_empty_candidate_sets += 1

                intent_summary[intent_name][
                    "empty_candidate_sets"
                ] += 1

            if not result["precondition"]["proceed"]:

                precondition_blocked += 1

            for candidate in result["candidates"]:

                evidence_flags.update(
                    candidate["evidence_flags"]
                )

            for obj in result["excluded_objects"]:

                exclusion_reasons.update(
                    obj["reasons"]
                )

            intent_summary[intent_name][
                "total_tests"
            ] += 1

            intent_summary[intent_name][
                "passed_tests"
            ] += int(evaluation["test_passed"])

            intent_summary[intent_name][
                "total_candidates"
            ] += result["eligible_candidate_count"]

            results.append({

                "test_id": len(results) + 1,

                "intent_name": intent_name,

                "context_time_ms":
                    round(context_time * 1000, 6),

                "extraction_time_ms":
                    round(extraction_time * 1000, 6),

                "evaluation": evaluation,

                "extraction_result": result
            })

            status = (
                "PASS"
                if evaluation["test_passed"]
                else "FAIL"
            )

            print(
                f"[{status}] "
                f"{intent_name} | "
                f"Scene {scene_id} | "
                f"Candidates: "
                f"{result['eligible_candidate_count']} | "
                f"Excluded: "
                f"{result['excluded_object_count']} | "
                f"{extraction_time * 1000:.4f} ms"
            )

            if not evaluation["test_passed"]:

                print(
                    "Failed checks:",
                    [
                        name
                        for name, passed
                        in evaluation["checks"].items()
                        if not passed
                    ]
                )

    # ==============================================
    # 6. BENCHMARK SUMMARY
    # ==============================================

    total_tests = len(results)

    passed_tests = sum(
        result["evaluation"]["test_passed"]
        for result in results
    )

    summary = {

        "total_scenes":
            len(scene_frames),

        "total_intents":
            len(TEST_INTENTS),

        "total_tests":
            total_tests,

        "passed_tests":
            passed_tests,

        "failed_tests":
            total_tests - passed_tests,

        "test_pass_percent": round(
            passed_tests / total_tests * 100,
            4
        ),

        "total_checks":
            total_checks,

        "passed_checks":
            passed_checks,

        "check_pass_percent": round(
            passed_checks / total_checks * 100,
            4
        ),

        "total_persistent_object_instances":
            total_objects,

        "total_candidate_instances":
            total_candidates,

        "total_excluded_instances":
            total_excluded,

        "candidate_retention_percent": round(
            total_candidates / total_objects * 100,
            4
        ) if total_objects else 0.0,

        "candidate_reduction_percent": round(
            total_excluded / total_objects * 100,
            4
        ) if total_objects else 0.0,

        "empty_candidate_sets":
            total_empty_candidate_sets,

        "precondition_blocked_requests":
            precondition_blocked,

        "evidence_flag_distribution":
            dict(evidence_flags),

        "exclusion_reason_distribution":
            dict(exclusion_reasons),

        "target_evidence_status_distribution":
            dict(target_statuses),

        "average_context_time_ms": round(
            sum(context_times)
            / total_tests * 1000,
            6
        ),

        "average_extraction_time_ms": round(
            sum(extraction_times)
            / total_tests * 1000,
            6
        ),

        "maximum_extraction_time_ms": round(
            max(extraction_times) * 1000,
            6
        ),

        "intent_summary":
            intent_summary,

        "llm_calls": 0,

        "new_model_inference_calls": 0,

        "total_benchmark_time": round(
            time.perf_counter() - start,
            6
        )
    }

    report = {

        "summary": summary,

        "limitations": [

            "Candidates represent tracks, not necessarily "
            "distinct physical subjects.",

            "Candidate eligibility does not verify "
            "semantic attributes.",

            "Temporal overlap has not been evaluated.",

            "Candidate extraction uses existing metadata "
            "and inherits its detection errors.",

            "Expected IDs are specific to the current "
            "video dataset."
        ],

        "results": results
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
            ensure_ascii=False
        )

    print("\n" + "=" * 60)

    print("CANDIDATE EXTRACTION BENCHMARK")

    print("=" * 60)

    print(json.dumps(summary, indent=4))

    print("\nReport saved:", OUTPUT_PATH)

if __name__ == "__main__":

    run_benchmark()