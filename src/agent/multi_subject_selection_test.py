
import json
import math
import time

from pathlib import Path
from copy import deepcopy
from collections import Counter

from .temporal_overlap_analyzer import (
    TemporalOverlapAnalyzer
)

from .multi_subject_selector import (
    MultiSubjectSelector
)


INPUT_PATH = Path(
    "output/temporal_overlap_test.json"
)

OUTPUT_PATH = Path(
    "output/multi_subject_selection_test.json"
)


WEIGHT_CONFIGURATIONS = {
    "default": (0.60, 0.30, 0.10),

    "relevance_dominant": (0.80, 0.10, 0.10),

    "temporal_dominant": (0.20, 0.70, 0.10),

    "balanced": (0.40, 0.40, 0.20),

    "weakest_member_dominant": (0.20, 0.20, 0.60)
}


EXPECTED_SINGLE_SUBJECTS = {
    1: "S1_ID2",
    2: "S2_ID1",
    3: "S3_ID1",
    4: "S4_ID1",
    5: "S5_ID1",
    6: "S6_ID1",
    7: "S7_ID2"
}


EXPECTED_MULTIPLE_SUBJECTS = {
    1: [],

    2: [],

    3: [],

    4: [],

    5: ["S5_ID1", "S5_ID5"],

    6: [],

    7: ["S7_ID2", "S7_ID3"]
}


# ==================================================
# 1. LOAD PREVIOUS TEMPORAL RESULTS
# ==================================================

def load_temporal_results():

    with INPUT_PATH.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        report = json.load(file)

    summary = report["summary"]

    failure_fields = [
        "failed_temporal_experiments",
        "failed_edge_case_tests",
        "failed_reference_tests"
    ]

    if any(
        summary[field] != 0
        for field in failure_fields
    ):
        raise ValueError(
            "Temporal benchmark contains failures."
        )

    if not all(
        summary[
            "threshold_monotonicity_checks"
        ].values()
    ):
        raise ValueError(
            "Threshold monotonicity checks failed."
        )

    return report["default_temporal_results"]


def make_weights(values):

    return dict(zip(
        [
            "mean_subject_score",
            "joint_temporal_coverage",
            "minimum_subject_score"
        ],
        values
    ))


# ==================================================
# 2. VALIDATE SELECTION RESULTS
# ==================================================

def evaluate_selection(
    selector,
    original,
    selected
):

    selected_ids = selected["selected_objects"]

    candidates = original["ranked_candidates"]

    candidate_ids = {
        candidate["object_id"]
        for candidate in candidates
    }

    status = selected["selection_status"]

    required_count = selected[
        "required_subject_count"
    ]

    best_group = selected["best_group"]

    evaluated = selected["evaluated_groups"]

    valid_groups = selected["ranked_valid_groups"]

    checks = {
        "selected_ids_eligible": (
            set(selected_ids) <= candidate_ids
        ),

        "selected_ids_unique": (
            len(selected_ids)
            == len(set(selected_ids))
        ),

        "selected_count_consistent": (
            selected["selected_subject_count"]
            == len(selected_ids)
        ),

        "required_count_respected": (
            status != "selected"
            or len(selected_ids) == required_count
        ),

        "nonselected_status_has_no_subjects": (
            status == "selected"
            or not selected_ids
        ),

        "selected_status_has_subjects": (
            status != "selected"
            or bool(selected_ids)
        ),

        "precondition_preserved": (
            selected["precondition"]
            == original["precondition"]
        ),

        "blocked_precondition_respected": (
            original["precondition"]["proceed"]
            or (
                status == "blocked_by_precondition"
                and not selected_ids
            )
        ),

        "attribute_verification_respected": (
            original["subject_mode"] != "specific"
            or original["attribute_verified"]
            or not selected_ids
        ),

        "combination_count_consistent": (
            selected["evaluated_combination_count"]
            == len(evaluated)
        ),

        "valid_combination_count_consistent": (
            selected["valid_combination_count"]
            == len(valid_groups)
        ),

        "rejected_combination_count_consistent": (
            selected["rejected_combination_count"]
            == len(evaluated) - len(valid_groups)
        ),

        "valid_groups_have_no_violations": all(
            group["valid"]
            and not group["violations"]
            for group in valid_groups
        ),

        "group_scores_in_range": all(
            -1e-9 <= group["group_score"] <= 1 + 1e-9
            for group in valid_groups
        ),

        "group_scores_sorted": (
            [g["group_score"] for g in valid_groups]
            == sorted(
                [
                    g["group_score"]
                    for g in valid_groups
                ],
                reverse=True
            )
        ),

        "best_group_consistent": (
            best_group
            == (
                valid_groups[0]
                if valid_groups
                else None
            )
        ),

        "selection_flags_consistent": (
            {
                candidate["object_id"]
                for candidate
                in selected["ranked_candidates"]
                if candidate["selection_status"]
                == "selected"
            } == set(selected_ids)
        ),

        "execution_feasibility_pending": (
            selected["execution_feasibility"]
            == "pending"
        ),

        "physical_identity_not_claimed": (
            selected["physical_identity_verified"]
            is False
        ),

        "candidate_order_preserved": (
            [
                c["object_id"]
                for c in selected["ranked_candidates"]
            ]
            ==
            [
                c["object_id"]
                for c in candidates
            ]
        )
    }

    # Verify every valid group's joint intersection
    # independently using frame membership checks.

    for index, group in enumerate(valid_groups):

        scene = selector.analyzer.get_scene(
            original["scene_id"]
        )

        frame_sets = [
            selector.analyzer.get_track_frames(
                original["scene_id"],
                object_id
            )["frames"]

            for object_id in group["object_ids"]
        ]

        expected_frames = [
            frame_id

            for frame_id in range(
                scene["start_frame"],
                scene["end_frame"]
            )

            if all(
                frame_id in frames
                for frames in frame_sets
            )
        ]

        checks[
            f"group_{index}_joint_intersection_correct"
        ] = (
            group["temporal_metrics"]["shared_frames"]
            == expected_frames
        )

        checks[
            f"group_{index}_temporal_constraints_valid"
        ] = selector.validate_group_overlap(
            group["temporal_metrics"]
        )["valid"]

        checks[
            f"group_{index}_score_contributions_correct"
        ] = math.isclose(
            group["group_score"],
            sum(
                group[
                    "group_score_contributions"
                ].values()
            ),
            abs_tol=1e-9
        )

    if status == "selected" and required_count > 1:

        checks["selected_group_matches_best"] = (
            best_group is not None
            and selected_ids == best_group["object_ids"]
        )

    if (
        required_count is not None
        and required_count > 1
        and selected["selection_search_complete"]
    ):

        checks["exhaustive_search_complete"] = (
            selected["evaluated_combination_count"]
            == selected["possible_combination_count"]
        )

    # Reverse the input candidate order for
    # multi-subject requests to verify determinism.

    if required_count is not None and required_count > 1:

        reversed_input = deepcopy(original)

        reversed_input["ranked_candidates"].reverse()

        repeated = selector.select_subjects(
            reversed_input
        )

        checks["deterministic_group_selection"] = (
            repeated["selected_objects"]
            == selected_ids

            and repeated["selection_status"]
            == status
        )

    return checks


# ==================================================
# 3. DATASET REFERENCE TESTS
# ==================================================

def run_reference_tests(default_results):

    results = []

    for record in default_results:

        name = record["intent_name"]

        scene_id = record["scene_id"]

        selection = record["selection_result"]

        if name == "single_person":

            expected = [
                EXPECTED_SINGLE_SUBJECTS[scene_id]
            ]

        elif name == "multiple_people":

            expected = (
                EXPECTED_MULTIPLE_SUBJECTS[scene_id]
            )

        elif selection["subject_mode"] == "multiple":

            # Use subject mode as fallback if the
            # earlier report uses a different intent name.

            expected = (
                EXPECTED_MULTIPLE_SUBJECTS[scene_id]
            )

        else:

            continue

        actual = selection["selected_objects"]

        results.append({
            "test_id": record["test_id"],

            "scene_id": scene_id,

            "intent_name": name,

            "expected_selected_objects": expected,

            "actual_selected_objects": actual,

            "passed": (
                sorted(expected) == sorted(actual)
            )
        })

    return results


# ==================================================
# 4. SYNTHETIC TRAJECTORY ANALYZER
# ==================================================

class SyntheticAnalyzer:

    def __init__(self, tracks, scene_length=30):

        self.tracks = tracks

        self.fps = 30.0

        self.scene_length = scene_length

        self.thresholds = {
            "min_shared_frames": 3,
            "min_scene_coverage_percent": 20.0,
            "min_continuous_seconds": 0.10
        }

    def get_scene(self, scene_id):

        return {
            "scene_id": scene_id,
            "start_frame": 0,
            "end_frame": self.scene_length
        }

    def get_track_frames(
        self,
        scene_id,
        object_id
    ):

        frames = self.tracks.get(object_id)

        return {
            "frames": frozenset(
                frames if frames is not None else []
            ),

            "status": (
                "available"
                if frames
                else "object_not_found"
            )
        }


def make_synthetic_analysis(
    tracks,
    scores,
    count,
    proceed=True
):

    candidates = [
        {
            "object_id": object_id,

            "subject_score": score,

            "evidence_completeness_percent": 100,

            "selection_status": "not_selected"
        }

        for object_id, score in scores.items()
    ]

    candidates.sort(
        key=lambda candidate: (
            candidate["subject_score"] is None,

            -candidate["subject_score"]
            if candidate["subject_score"] is not None
            else 0,

            candidate["object_id"]
        )
    )

    analyzer = SyntheticAnalyzer(tracks)

    analysis = {
        "scene_id": 1,

        "subject_mode": (
            "single" if count == 1 else "multiple"
        ),

        "requested_subject_count": count,

        "attribute_verified": False,

        "precondition": {
            "proceed": proceed,

            "reason": (
                None
                if proceed
                else "Synthetic blocked request."
            )
        },

        "ranked_candidates": candidates,

        "temporal_thresholds": deepcopy(
            analyzer.thresholds
        )
    }

    return analyzer, analysis


# ==================================================
# 5. SYNTHETIC EDGE-CASE TESTS
# ==================================================

def run_edge_case_tests():

    results = []

    def add(name, passed):

        results.append({
            "name": name,
            "passed": bool(passed)
        })

    # 1. Full group overlap
    metrics = MultiSubjectSelector.calculate_group_overlap(
        [
            set(range(10)),
            set(range(10)),
            set(range(10))
        ],
        30,
        30
    )

    add(
        "complete_three_subject_overlap",
        metrics["shared_frame_count"] == 10
        and metrics["group_temporal_iou"] == 1
    )

    # 2. Pairwise overlap without joint overlap
    a = set(range(0, 10))
    b = set(range(5, 15))
    c = set(range(0, 5)) | set(range(10, 15))

    metrics = MultiSubjectSelector.calculate_group_overlap(
        [a, b, c],
        30,
        30
    )

    add(
        "pairwise_overlap_without_group_overlap",
        bool(a & b)
        and bool(b & c)
        and bool(a & c)
        and metrics["shared_frame_count"] == 0
    )

    # 3. Missing observations are not interpolated
    metrics = MultiSubjectSelector.calculate_group_overlap(
        [
            {0, 2, 4},
            {1, 3, 5}
        ],
        30,
        30
    )

    add(
        "disconnected_tracks_no_overlap",
        metrics["shared_frame_count"] == 0
    )

    # 4. Greedy top-K failure
    analyzer, analysis = make_synthetic_analysis(
        {
            "A": set(range(0, 15)),
            "B": set(range(15, 30)),
            "C": set(range(0, 12))
        },
        {
            "A": 0.95,
            "B": 0.90,
            "C": 0.75
        },
        2
    )

    selector = MultiSubjectSelector(analyzer)

    result = selector.select_subjects(analysis)

    add(
        "non_greedy_valid_pair_selection",
        result["selected_objects"] == ["A", "C"]
        and result["evaluated_combination_count"] == 3
        and result["valid_combination_count"] == 1
    )

    # 5. Valid three-subject selection
    analyzer, analysis = make_synthetic_analysis(
        {
            "A": set(range(30)),
            "B": set(range(5, 25)),
            "C": set(range(10, 20))
        },
        {
            "A": 0.9,
            "B": 0.8,
            "C": 0.7
        },
        3
    )

    selector = MultiSubjectSelector(analyzer)

    result = selector.select_subjects(analysis)

    add(
        "valid_three_subject_selection",
        result["selected_objects"] == ["A", "B", "C"]
        and result["best_group"][
            "temporal_metrics"
        ]["shared_frame_count"] == 10
    )

    # 6. No joint overlap despite pairwise observations
    analyzer, analysis = make_synthetic_analysis(
        {
            "A": a,
            "B": b,
            "C": c
        },
        {
            "A": 0.9,
            "B": 0.8,
            "C": 0.7
        },
        3
    )

    selector = MultiSubjectSelector(analyzer)

    result = selector.select_subjects(analysis)

    add(
        "reject_invalid_three_subject_group",
        result["selection_status"]
        == "insufficient_evidence"
        and not result["selected_objects"]
    )

    # 7. Missing trajectory
    analyzer, analysis = make_synthetic_analysis(
        {
            "A": set(range(30))
        },
        {
            "A": 0.9,
            "B": 0.8
        },
        2
    )

    selector = MultiSubjectSelector(analyzer)

    result = selector.select_subjects(analysis)

    add(
        "missing_trajectory_rejected",
        result["selection_status"]
        == "insufficient_evidence"
        and result["valid_combination_count"] == 0
    )

    # 8. Unscorable subject
    analyzer, analysis = make_synthetic_analysis(
        {
            "A": set(range(30)),
            "B": set(range(30))
        },
        {
            "A": 0.9,
            "B": None
        },
        2
    )

    selector = MultiSubjectSelector(analyzer)

    result = selector.select_subjects(analysis)

    add(
        "unscorable_subject_not_forced",
        result["selection_status"]
        == "insufficient_evidence"
    )

    # 9. Blocked precondition
    analyzer, analysis = make_synthetic_analysis(
        {
            "A": set(range(30)),
            "B": set(range(30))
        },
        {
            "A": 0.9,
            "B": 0.8
        },
        2,
        proceed=False
    )

    selector = MultiSubjectSelector(analyzer)

    result = selector.select_subjects(analysis)

    add(
        "blocked_precondition_respected",
        result["selection_status"]
        == "blocked_by_precondition"
        and not result["selected_objects"]
        and result["evaluated_combination_count"] == 0
    )

    # 10. Insufficient candidate count
    analyzer, analysis = make_synthetic_analysis(
        {
            "A": set(range(30))
        },
        {
            "A": 0.9
        },
        2
    )

    selector = MultiSubjectSelector(analyzer)

    result = selector.select_subjects(analysis)

    add(
        "insufficient_candidate_count",
        result["selection_status"]
        == "insufficient_evidence"
    )

    # 11. Single-subject selection
    analyzer, analysis = make_synthetic_analysis(
        {
            "A": set(range(30)),
            "B": set(range(30))
        },
        {
            "A": 0.9,
            "B": 0.8
        },
        1
    )

    selector = MultiSubjectSelector(analyzer)

    result = selector.select_subjects(analysis)

    add(
        "single_subject_selection",
        result["selected_objects"] == ["A"]
    )

    # 12. Equal group scores
    analyzer, analysis = make_synthetic_analysis(
        {
            "A": set(range(30)),
            "B": set(range(30)),
            "C": set(range(30))
        },
        {
            "A": 0.8,
            "B": 0.8,
            "C": 0.8
        },
        2
    )

    selector = MultiSubjectSelector(analyzer)

    result = selector.select_subjects(analysis)

    add(
        "deterministic_group_tie_breaking",
        result["selected_objects"] == ["A", "B"]
        and result["valid_combination_count"] == 3
    )

    # 13. Search limit
    limited_selector = MultiSubjectSelector(
        analyzer,
        max_combinations=2
    )

    result = limited_selector.select_subjects(
        analysis
    )

    add(
        "combination_search_limit",
        result["selection_status"]
        == "search_limit_exceeded"
        and result["possible_combination_count"] == 3
        and result["evaluated_combination_count"] == 0
    )

    # 14. Group score numerical reference
    scoring = selector.calculate_group_score(
        [0.8, 0.6],
        50
    )

    add(
        "group_score_reference",
        math.isclose(
            scoring["group_score"],
            0.63,
            abs_tol=1e-9
        )
    )

    # 15. Insufficient continuous overlap
    metrics = selector.calculate_group_overlap(
        [
            {0, 2, 4, 6, 8, 10},
            {0, 2, 4, 6, 8, 10}
        ],
        30,
        30
    )

    validation = selector.validate_group_overlap(
        metrics
    )

    add(
        "reject_discontinuous_overlap",
        not validation["valid"]
        and "insufficient_continuous_overlap"
        in validation["violations"]
    )

    # 16. Invalid group weights
    try:

        MultiSubjectSelector(
            analyzer,
            weights=make_weights((0, 0, 0))
        )

        passed = False

    except ValueError:

        passed = True

    add("reject_zero_weights", passed)

    # 17. Duplicate candidates
    duplicate = deepcopy(analysis)

    duplicate["ranked_candidates"].append(
        deepcopy(
            duplicate["ranked_candidates"][0]
        )
    )

    try:

        selector.select_subjects(duplicate)

        passed = False

    except ValueError:

        passed = True

    add("reject_duplicate_candidates", passed)

    # 18. Unspecified automatic subject count
    automatic = deepcopy(analysis)

    automatic["subject_mode"] = "auto"

    automatic["requested_subject_count"] = None

    result = selector.select_subjects(automatic)

    add(
        "defer_automatic_subject_count",
        result["selection_status"] == "deferred"
        and not result["selected_objects"]
    )

    # 19. Unverified specific attribute
    specific = deepcopy(analysis)

    specific["subject_mode"] = "specific"

    specific["requested_subject_count"] = 1

    result = selector.select_subjects(specific)

    add(
        "reject_unverified_specific_subject",
        result["selection_status"]
        == "insufficient_evidence"
        and not result["selected_objects"]
    )

    # 20. Empty group frame sets
    try:

        selector.calculate_group_overlap(
            [],
            30,
            30
        )

        passed = False

    except ValueError:

        passed = True

    add("reject_empty_group", passed)

    return results


# ==================================================
# 6. GROUP WEIGHT SENSITIVITY BENCHMARK
# ==================================================

def run_benchmark():

    benchmark_start = time.perf_counter()

    records = load_temporal_results()

    analyzer = TemporalOverlapAnalyzer()

    all_results = []

    default_results = []

    configuration_summary = {}

    baseline_selections = {}

    selection_times = []

    total_checks = 0

    passed_checks = 0

    for configuration, values in (
        WEIGHT_CONFIGURATIONS.items()
    ):

        selector = MultiSubjectSelector(
            analyzer,
            weights=make_weights(values)
        )

        status_counts = Counter()

        multi_status_counts = Counter()

        rejection_reasons = Counter()

        passed_tests = 0

        evaluated_combinations = 0

        valid_combinations = 0

        changed_selections = 0

        comparable_selections = 0

        unchanged_selections = 0

        config_times = []

        for record in records:

            original = record["analysis_result"]

            original_copy = deepcopy(original)

            start = time.perf_counter()

            selected = selector.select_subjects(
                original
            )

            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000

            selection_times.append(elapsed_ms)

            config_times.append(elapsed_ms)

            checks = evaluate_selection(
                selector,
                original,
                selected
            )

            checks["original_input_unchanged"] = (
                original == original_copy
            )

            passed = all(checks.values())

            passed_tests += int(passed)

            total_checks += len(checks)

            passed_checks += sum(checks.values())

            status = selected["selection_status"]

            status_counts[status] += 1

            if original["subject_mode"] == "multiple":

                multi_status_counts[status] += 1

            evaluated_combinations += selected[
                "evaluated_combination_count"
            ]

            valid_combinations += selected[
                "valid_combination_count"
            ]

            for group in selected["evaluated_groups"]:

                if not group["valid"]:

                    rejection_reasons.update(
                        group["violations"]
                    )

            test_id = record["test_id"]

            current_ids = tuple(sorted(
                selected["selected_objects"]
            ))

            if configuration == "default":

                baseline_selections[test_id] = (
                    status,
                    current_ids
                )

            else:

                baseline = baseline_selections[
                    test_id
                ]

                comparable_selections += 1

                if baseline == (status, current_ids):

                    unchanged_selections += 1

                else:

                    changed_selections += 1

            result = {
                "test_id": test_id,

                "intent_name": record["intent_name"],

                "scene_id": original["scene_id"],

                "configuration": configuration,

                "selection_time_ms": elapsed_ms,

                "test_passed": passed,

                "checks": checks,

                "selection_result": selected
            }

            all_results.append(result)

            if configuration == "default":

                default_results.append(result)

            if not passed:

                print(
                    "[FAIL]",
                    configuration,
                    test_id,
                    [
                        name
                        for name, value in checks.items()
                        if not value
                    ]
                )

        configuration_summary[configuration] = {
            "total_tests": len(records),

            "passed_tests": passed_tests,

            "selection_status_distribution":
                dict(status_counts),

            "multiple_subject_status_distribution":
                dict(multi_status_counts),

            "evaluated_combinations":
                evaluated_combinations,

            "valid_combinations":
                valid_combinations,

            "rejected_combinations": (
                evaluated_combinations
                - valid_combinations
            ),

            "group_rejection_reasons":
                dict(rejection_reasons),

            "comparable_selections":
                comparable_selections,

            "unchanged_selections":
                unchanged_selections,

            "changed_selections":
                changed_selections,

            "selection_stability_percent": (
                unchanged_selections
                / comparable_selections * 100
                if comparable_selections
                else None
            ),

            "average_selection_ms": (
                sum(config_times)
                / len(config_times)
            )
        }

        print(
            f"[{configuration}] "
            f"Passed: {passed_tests}/{len(records)} | "
            f"Groups: {evaluated_combinations} | "
            f"Valid: {valid_combinations} | "
            f"Selected: {status_counts['selected']}"
        )

    # ==============================================
    # 7. EDGE AND REFERENCE TESTS
    # ==============================================

    edge_results = run_edge_case_tests()

    reference_results = run_reference_tests(
        default_results
    )

    edge_passed = sum(
        item["passed"]
        for item in edge_results
    )

    reference_passed = sum(
        item["passed"]
        for item in reference_results
    )

    # ==============================================
    # 8. DEFAULT MULTI-SUBJECT ANALYSIS
    # ==============================================

    multi_subject_results = []

    for record in default_results:

        selection = record["selection_result"]

        if selection["subject_mode"] != "multiple":

            continue

        best_group = selection["best_group"]

        multi_subject_results.append({
            "scene_id": record["scene_id"],

            "status": selection["selection_status"],

            "selected_objects":
                selection["selected_objects"],

            "evaluated_combinations":
                selection["evaluated_combination_count"],

            "valid_combinations":
                selection["valid_combination_count"],

            "best_group_score": (
                best_group["group_score"]
                if best_group is not None
                else None
            ),

            "shared_frames": (
                best_group["temporal_metrics"][
                    "shared_frame_count"
                ]
                if best_group is not None
                else None
            )
        })

    # ==============================================
    # 9. BENCHMARK SUMMARY
    # ==============================================

    total_tests = len(all_results)

    passed_tests = sum(
        item["test_passed"]
        for item in all_results
    )

    summary = {
        "total_temporal_results": len(records),

        "total_weight_configurations":
            len(WEIGHT_CONFIGURATIONS),

        "total_selection_experiments":
            total_tests,

        "passed_selection_experiments":
            passed_tests,

        "failed_selection_experiments": (
            total_tests - passed_tests
        ),

        "selection_test_pass_percent": (
            passed_tests / total_tests * 100
        ),

        "total_individual_checks":
            total_checks,

        "passed_individual_checks":
            passed_checks,

        "total_edge_case_tests":
            len(edge_results),

        "passed_edge_case_tests":
            edge_passed,

        "failed_edge_case_tests": (
            len(edge_results) - edge_passed
        ),

        "total_reference_tests":
            len(reference_results),

        "passed_reference_tests":
            reference_passed,

        "failed_reference_tests": (
            len(reference_results)
            - reference_passed
        ),

        "reference_coverage_complete": (
            len(reference_results) == 14
        ),

        "total_evaluated_combinations": sum(
            item["evaluated_combinations"]
            for item in configuration_summary.values()
        ),

        "total_valid_combinations": sum(
            item["valid_combinations"]
            for item in configuration_summary.values()
        ),

        "configuration_summary":
            configuration_summary,

        "default_multi_subject_results":
            multi_subject_results,

        "average_selection_time_ms": (
            sum(selection_times)
            / len(selection_times)
        ),

        "maximum_selection_time_ms":
            max(selection_times),

        "llm_calls": 0,

        "new_model_inference_calls": 0,

        "total_benchmark_time": (
            time.perf_counter() - benchmark_start
        )
    }

    report = {
        "summary": summary,

        "weight_configurations":
            WEIGHT_CONFIGURATIONS,

        "edge_case_results":
            edge_results,

        "reference_results":
            reference_results,

        "default_selection_results":
            default_results,

        "results":
            all_results,

        "limitations": [
            "Group scoring weights are heuristic.",

            "Temporal compatibility does not verify "
            "distinct physical identities.",

            "Geometric crop feasibility remains pending.",

            "Full-scene and unspecified subject counts "
            "are deferred to later reasoning.",

            "Exhaustive search is limited by the "
            "configured combination budget.",

            "Reference selections are derived from "
            "existing metadata, not independent labels."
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

    print("\n" + "=" * 60)

    print("MULTI-SUBJECT SELECTION BENCHMARK")

    print("=" * 60)

    print(json.dumps(summary, indent=4))

    print("\nReport saved:", OUTPUT_PATH)


if __name__ == "__main__":

    run_benchmark()
