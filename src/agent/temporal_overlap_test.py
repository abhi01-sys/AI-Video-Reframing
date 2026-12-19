
import json
import math
import time

from pathlib import Path
from copy import deepcopy
from collections import Counter

from .temporal_overlap_analyzer import (
    TemporalOverlapAnalyzer
)

INPUT_PATH = Path(
    "output/subject_scoring_test.json"
)

OUTPUT_PATH = Path(
    "output/temporal_overlap_test.json"
)

THRESHOLD_CONFIGURATIONS = {
    "default": {
        "min_shared_frames": 3,
        "min_scene_coverage_percent": 20.0,
        "min_continuous_seconds": 0.10
    },

    "relaxed": {
        "min_shared_frames": 1,
        "min_scene_coverage_percent": 5.0,
        "min_continuous_seconds": 0.0
    },

    "strict": {
        "min_shared_frames": 5,
        "min_scene_coverage_percent": 50.0,
        "min_continuous_seconds": 0.20
    }
}

# ==================================================
# 1. LOAD PREVIOUS RANKING RESULTS
# ==================================================

def load_ranking_results():

    with INPUT_PATH.open(
        "r", encoding="utf-8-sig"
    ) as file:

        report = json.load(file)

    summary = report["summary"]

    if (
        summary["failed_ranking_experiments"] != 0
        or summary["failed_edge_case_tests"] != 0
    ):
        raise ValueError(
            "Subject scoring benchmark contains failures."
        )

    return report["default_ranked_results"]

# ==================================================
# 2. SYNTHETIC EDGE-CASE TESTING
# ==================================================

def run_edge_case_tests(analyzer):

    results = []

    def add(name, passed):

        results.append({
            "name": name,
            "passed": bool(passed)
        })

    calculate = analyzer.calculate_overlap

    # Complete overlap
    metrics = calculate(
        {0, 1, 2, 3, 4},
        {0, 1, 2, 3, 4},
        10,
        30
    )

    add(
        "complete_overlap",
        metrics["temporal_iou"] == 1
        and metrics["shared_frame_count"] == 5
    )

    # No overlap
    metrics = calculate(
        {0, 1, 2},
        {3, 4, 5},
        10,
        30
    )

    add(
        "no_overlap",
        metrics["shared_frame_count"] == 0
        and metrics["temporal_iou"] == 0
        and analyzer.classify_pair(metrics) == "no_overlap"
    )

    # Partial overlap
    metrics = calculate(
        {0, 1, 2, 3, 4},
        {3, 4, 5, 6, 7},
        10,
        30
    )

    add(
        "partial_overlap",
        metrics["shared_frame_count"] == 2
        and math.isclose(
            metrics["temporal_iou"],
            2 / 8
        )
    )

    # One track contained inside another
    metrics = calculate(
        set(range(10)),
        {3, 4, 5},
        10,
        30
    )

    add(
        "contained_track",
        metrics["overlap_coefficient"] == 1
        and metrics["temporal_iou"] == 0.3
    )

    # Disconnected overlap
    metrics = calculate(
        {0, 1, 4, 5, 9},
        {0, 1, 4, 5, 9},
        10,
        30
    )

    add(
        "disconnected_overlap",
        metrics["shared_frame_count"] == 5
        and len(
            metrics["continuous_overlap_runs"]
        ) == 3
        and metrics[
            "longest_continuous_overlap_frames"
        ] == 2
    )

    # Missing frames must not be interpolated
    metrics = calculate(
        {0, 2, 4},
        {1, 3, 5},
        6,
        30
    )

    add(
        "overlapping_ranges_without_shared_frames",
        metrics["shared_frame_count"] == 0
    )

    # Duplicate frame IDs
    metrics = calculate(
        [0, 0, 1, 1, 2],
        [1, 1, 2, 3],
        10,
        30
    )

    add(
        "duplicate_frame_handling",
        metrics["subject_a_frames"] == 3
        and metrics["shared_frame_count"] == 2
    )

    # Empty frame set
    metrics = calculate(
        set(),
        {0, 1, 2},
        10,
        30
    )

    add(
        "one_empty_track",
        metrics["shared_frame_count"] == 0
        and metrics["overlap_coefficient"] is None
    )

    # Both frame sets empty
    metrics = calculate(
        set(),
        set(),
        10,
        30
    )

    add(
        "both_empty_tracks",
        metrics["temporal_iou"] is None
    )

    # Continuous duration
    metrics = calculate(
        set(range(15)),
        set(range(15)),
        30,
        30
    )

    add(
        "continuous_duration",
        math.isclose(
            metrics[
                "longest_continuous_overlap_seconds"
            ],
            0.5
        )
    )

    # Strong overlap
    metrics = calculate(
        set(range(20)),
        set(range(5, 20)),
        30,
        30
    )

    add(
        "compatible_pair",
        analyzer.classify_pair(metrics) == "compatible"
    )

    # Weak overlap
    metrics = calculate(
        set(range(20)),
        {19, 20, 21},
        30,
        30
    )

    add(
        "weak_overlap",
        analyzer.classify_pair(metrics) == "weak_overlap"
    )

    # Symmetric temporal IoU
    a = {0, 1, 2, 3}
    b = {2, 3, 4}

    forward = calculate(a, b, 10, 30)
    reverse = calculate(b, a, 10, 30)

    add(
        "symmetric_overlap",
        forward["temporal_iou"]
        == reverse["temporal_iou"]
        and forward["shared_frame_count"]
        == reverse["shared_frame_count"]
    )

    # Pairwise overlap does not guarantee
    # simultaneous overlap of three subjects.
    a = {0, 1}
    b = {1, 2}
    c = {0, 2}

    add(
        "pairwise_overlap_without_group_overlap",
        bool(a & b)
        and bool(b & c)
        and bool(a & c)
        and not (a & b & c)
    )

    # Missing object
    missing = analyzer.get_track_frames(
        1, "UNKNOWN_OBJECT"
    )

    add(
        "unknown_object",
        missing["status"] == "object_not_found"
    )

    # Invalid self-pair
    try:

        analyzer.analyze_pair(
            1, "S1_ID1", "S1_ID1"
        )

        passed = False

    except ValueError:

        passed = True

    add("reject_self_pair", passed)

    # Invalid FPS
    try:

        calculate({0}, {0}, 10, 0)

        passed = False

    except ValueError:

        passed = True

    add("reject_invalid_fps", passed)

    # Invalid scene length
    try:

        calculate({0}, {0}, 0, 30)

        passed = False

    except ValueError:

        passed = True

    add("reject_invalid_scene_length", passed)

    # Invalid thresholds
    try:

        analyzer.validate_thresholds({
            "min_shared_frames": 0,
            "min_scene_coverage_percent": 20,
            "min_continuous_seconds": 0.1
        })

        passed = False

    except ValueError:

        passed = True

    add("reject_invalid_threshold", passed)

    return results

# ==================================================
# 3. VALIDATE REAL SCENE ANALYSIS
# ==================================================

def evaluate_analysis(original, analyzed):

    candidates = original["ranked_candidates"]

    pairs = analyzed["pairwise_overlap_results"]

    matrix = analyzed["temporal_compatibility_matrix"]

    cooccurrence = analyzed["cooccurrence_analysis"]

    object_ids = [
        candidate["object_id"]
        for candidate in candidates
    ]

    expected_pairs = (
        len(candidates)
        * (len(candidates) - 1)
        // 2
    )

    checks = {
        "pair_count_correct":
            len(pairs) == expected_pairs,

        "candidate_ranking_preserved":
            analyzed["ranked_candidates"] == candidates,

        "matrix_rows_correct":
            set(matrix) == set(object_ids),

        "matrix_columns_correct":
            all(
                set(matrix[object_id]) == set(object_ids)
                for object_id in object_ids
            ),

        "matrix_symmetric":
            all(
                matrix[a][b] == matrix[b][a]
                for a in object_ids
                for b in object_ids
            ),

        "trajectory_counts_match":
            all(
                item["frame_count_matches"]
                for item in analyzed["trajectory_checks"]
            ),

        "trajectory_evidence_available":
            all(
                item["status"] == "available"
                for item in analyzed["trajectory_checks"]
            ),

        "cooccurrence_distribution_valid":
            sum(
                cooccurrence[
                    "cooccurrence_distribution"
                ].values()
            ) == original["total_scene_frames"],

        "maximum_count_valid":
            0 <= cooccurrence[
                "maximum_simultaneous_tracks"
            ] <= len(candidates),

        "precondition_preserved":
            analyzed["precondition"]
            == original["precondition"],

        "blocked_precondition_respected":
            original["precondition"]["proceed"]
            or analyzed["temporal_feasibility"]
            == "blocked_by_precondition",

        "no_premature_selection":
            analyzed["final_subject_selection_status"]
            == "pending",

        "execution_feasibility_pending":
            analyzed["execution_feasibility"]
            == "pending"
    }

    for index, pair in enumerate(pairs):

        metrics = pair["metrics"]

        if metrics is None:

            checks[f"pair_{index}_metrics_available"] = False

            continue

        shared = metrics["shared_frame_count"]

        union = metrics["union_frame_count"]

        checks[f"pair_{index}_shared_count_valid"] = (
            0 <= shared <= min(
                metrics["subject_a_frames"],
                metrics["subject_b_frames"]
            )
        )

        checks[f"pair_{index}_union_correct"] = (
            union
            == metrics["subject_a_frames"]
            + metrics["subject_b_frames"]
            - shared
        )

        checks[f"pair_{index}_tiou_correct"] = (
            math.isclose(
                metrics["temporal_iou"],
                shared / union,
                abs_tol=1e-9
            )
            if union
            else metrics["temporal_iou"] is None
        )

        checks[f"pair_{index}_coverage_valid"] = (
            0 <= metrics[
                "simultaneous_scene_coverage_percent"
            ] <= 100
        )

        checks[f"pair_{index}_runs_correct"] = (
            sum(
                run["frame_count"]
                for run in metrics[
                    "continuous_overlap_runs"
                ]
            ) == shared
        )

        checks[f"pair_{index}_shared_frames_correct"] = (
            len(set(metrics["shared_frames"])) == shared
        )

        checks[f"pair_{index}_continuous_overlap_valid"] = (
            0 <= metrics[
                "longest_continuous_overlap_frames"
            ] <= shared
        )

    return checks

# ==================================================
# 4. DATASET-SPECIFIC REFERENCE CHECKS
# ==================================================

def run_reference_tests(analyzer):

    results = []

    reference_cases = [
        (1, "S1_ID1", "S1_ID2", 0, "no_overlap"),

        (5, "S5_ID1", "S5_ID5", 31, "compatible"),

        (5, "S5_ID1", "S5_ID2", 7, "weak_overlap"),

        (5, "S5_ID2", "S5_ID5", 1, "weak_overlap"),

        (7, "S7_ID2", "S7_ID3", 31, "compatible"),

        (7, "S7_ID1", "S7_ID3", 0, "no_overlap")
    ]

    for (
        scene_id,
        object_a,
        object_b,
        expected_shared,
        expected_status
    ) in reference_cases:

        pair = analyzer.analyze_pair(
            scene_id, object_a, object_b
        )

        actual_shared = (
            pair["metrics"]["shared_frame_count"]
            if pair["metrics"] is not None
            else None
        )

        passed = (
            actual_shared == expected_shared
            and pair["compatibility_status"]
            == expected_status
        )

        results.append({
            "scene_id": scene_id,
            "object_a": object_a,
            "object_b": object_b,
            "expected_shared_frames": expected_shared,
            "actual_shared_frames": actual_shared,
            "expected_status": expected_status,
            "actual_status": pair["compatibility_status"],
            "passed": passed
        })

    return results

# ==================================================
# 5. THRESHOLD SENSITIVITY BENCHMARK
# ==================================================

def run_benchmark():

    benchmark_start = time.perf_counter()

    records = load_ranking_results()

    all_results = []

    default_results = []

    configuration_summary = {}

    total_checks = 0

    passed_checks = 0

    analysis_times = []

    for configuration, thresholds in (
        THRESHOLD_CONFIGURATIONS.items()
    ):

        analyzer = TemporalOverlapAnalyzer(
            thresholds=thresholds
        )

        pair_statuses = Counter()

        temporal_statuses = Counter()

        multiple_subject_statuses = Counter()

        config_passed = 0

        config_pair_count = 0

        config_times = []

        for record in records:

            original = record["ranking_result"]

            original_copy = deepcopy(original)

            start = time.perf_counter()

            analyzed = analyzer.analyze_candidates(
                original
            )

            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000

            analysis_times.append(elapsed_ms)

            config_times.append(elapsed_ms)

            checks = evaluate_analysis(
                original, analyzed
            )

            checks["original_input_unchanged"] = (
                original == original_copy
            )

            passed = all(checks.values())

            config_passed += int(passed)

            total_checks += len(checks)

            passed_checks += sum(checks.values())

            pairs = analyzed[
                "pairwise_overlap_results"
            ]

            config_pair_count += len(pairs)

            pair_statuses.update(
                pair["compatibility_status"]
                for pair in pairs
            )

            status = analyzed["temporal_feasibility"]

            temporal_statuses[status] += 1

            if original["subject_mode"] == "multiple":

                multiple_subject_statuses[status] += 1

            result = {
                "test_id": record["test_id"],
                "intent_name": record["intent_name"],
                "scene_id": original["scene_id"],
                "configuration": configuration,
                "analysis_time_ms": elapsed_ms,
                "checks": checks,
                "test_passed": passed,
                "analysis_result": analyzed
            }

            all_results.append(result)

            if configuration == "default":

                default_results.append(result)

            if not passed:

                print(
                    "[FAIL]",
                    configuration,
                    record["test_id"],
                    [
                        name
                        for name, value in checks.items()
                        if not value
                    ]
                )

        configuration_summary[configuration] = {
            "total_tests": len(records),

            "passed_tests": config_passed,

            "pairwise_analyses": config_pair_count,

            "pair_status_distribution":
                dict(pair_statuses),

            "temporal_status_distribution":
                dict(temporal_statuses),

            "multiple_subject_status_distribution":
                dict(multiple_subject_statuses),

            "average_analysis_ms":
                sum(config_times) / len(config_times)
        }

        print(
            f"[{configuration}] "
            f"Passed: {config_passed}/{len(records)} | "
            f"Pairs: {config_pair_count} | "
            f"Compatible: {pair_statuses['compatible']}"
        )

    # ==============================================
    # 6. EDGE AND REFERENCE TESTS
    # ==============================================

    analyzer = TemporalOverlapAnalyzer()

    edge_results = run_edge_case_tests(analyzer)

    reference_results = run_reference_tests(analyzer)

    edge_passed = sum(
        result["passed"]
        for result in edge_results
    )

    reference_passed = sum(
        result["passed"]
        for result in reference_results
    )

    # ==============================================
    # 7. THRESHOLD MONOTONICITY
    # ==============================================

    compatible_sets = {}

    for configuration in THRESHOLD_CONFIGURATIONS:

        compatible_sets[configuration] = {
            (
                result["test_id"],
                tuple(sorted(pair))
            )
            for result in all_results
            if result["configuration"] == configuration
            for pair in result[
                "analysis_result"
            ]["compatible_pairs"]
        }

    threshold_checks = {
        "strict_subset_of_default": (
            compatible_sets["strict"]
            <= compatible_sets["default"]
        ),

        "default_subset_of_relaxed": (
            compatible_sets["default"]
            <= compatible_sets["relaxed"]
        )
    }

    # ==============================================
    # 8. BENCHMARK SUMMARY
    # ==============================================

    total_tests = len(all_results)

    passed_tests = sum(
        result["test_passed"]
        for result in all_results
    )

    unique_pairs = {
        (
            result["scene_id"],
            tuple(sorted([
                pair["object_a"],
                pair["object_b"]
            ]))
        )
        for result in default_results
        for pair in result[
            "analysis_result"
        ]["pairwise_overlap_results"]
    }

    summary = {
        "total_ranking_results": len(records),

        "total_threshold_configurations":
            len(THRESHOLD_CONFIGURATIONS),

        "total_temporal_experiments": total_tests,

        "passed_temporal_experiments": passed_tests,

        "failed_temporal_experiments":
            total_tests - passed_tests,

        "test_pass_percent":
            passed_tests / total_tests * 100,

        "total_individual_checks": total_checks,

        "passed_individual_checks": passed_checks,

        "unique_scene_subject_pairs":
            len(unique_pairs),

        "total_pairwise_analyses": sum(
            item["pairwise_analyses"]
            for item in configuration_summary.values()
        ),

        "total_edge_case_tests": len(edge_results),

        "passed_edge_case_tests": edge_passed,

        "failed_edge_case_tests":
            len(edge_results) - edge_passed,

        "total_reference_tests":
            len(reference_results),

        "passed_reference_tests": reference_passed,

        "failed_reference_tests":
            len(reference_results) - reference_passed,

        "threshold_monotonicity_checks":
            threshold_checks,

        "configuration_summary":
            configuration_summary,

        "average_analysis_time_ms":
            sum(analysis_times) / len(analysis_times),

        "maximum_analysis_time_ms":
            max(analysis_times),

        "llm_calls": 0,

        "new_model_inference_calls": 0,

        "total_benchmark_time":
            time.perf_counter() - benchmark_start
    }

    report = {
        "summary": summary,

        "threshold_configurations":
            THRESHOLD_CONFIGURATIONS,

        "edge_case_results": edge_results,

        "reference_results": reference_results,

        "default_temporal_results": default_results,

        "results": all_results,

        "limitations": [
            "Temporal overlap does not prove physical identity.",

            "Co-occurrence counts tracked IDs, not verified "
            "distinct physical subjects.",

            "Pairwise compatibility does not guarantee "
            "simultaneous overlap of larger groups.",

            "Thresholds are heuristic and dataset dependent.",

            "Missing trajectories are not interpolated.",

            "Geometric crop feasibility remains unverified.",

            "Reference tests use previously observed "
            "trajectory ranges, not independent ground truth."
        ]
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    with OUTPUT_PATH.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    print("\n" + "=" * 60)

    print("TEMPORAL OVERLAP BENCHMARK")

    print("=" * 60)

    print(json.dumps(summary, indent=4))

    print("\nReport saved:", OUTPUT_PATH)

if __name__ == "__main__":

    run_benchmark()