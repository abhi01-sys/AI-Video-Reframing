import json
import time

from enum import Enum
from pathlib import Path
from copy import deepcopy
from dataclasses import dataclass, asdict
from collections import Counter


# ==========================================
# 1. CONFIGURATION
# ==========================================

OUTPUT_DIR = Path("output")

REPORT_PATH = (
    OUTPUT_DIR / "error_classification_test.json"
)

SOURCE_REPORTS = {
    "structural": {
        "filename": "structural_validation_test.json",
        "phase": "9.8.2",
        "flag": "structural_validation_passed"
    },

    "semantic": {
        "filename": "semantic_plan_validation_test.json",
        "phase": "9.8.3",
        "flag": "semantic_validation_passed"
    },

    "geometry_execution": {
        "filename": "geometry_execution_validation_test.json",
        "phase": "9.8.4",
        "flag": "geometry_execution_validation_passed"
    }
}


# ==========================================
# 2. ERROR CATEGORIES
# ==========================================

class ErrorCategory(str, Enum):

    STRUCTURAL = "structural"

    SEMANTIC = "semantic"

    GEOMETRY = "geometry"

    MISSING_EVIDENCE = "missing_evidence"

    CAPABILITY = "capability"

    INTENT_CONFLICT = "intent_conflict"

    UNKNOWN = "unknown"


# ==========================================
# 3. RECOVERY ACTIONS
# ==========================================

class RecoveryAction(str, Enum):

    BLOCK = "block_and_investigate"

    CLARIFY = "request_clarification"

    ACQUIRE_EVIDENCE = "acquire_evidence"

    VERIFY_CAPABILITY = "verify_capability"

    REGENERATE = "regenerate_plan"

    REPAIR = "deterministic_repair"

    FALLBACK = "evaluate_fallback"


ACTION_PRIORITIES = {

    RecoveryAction.BLOCK: 0,

    RecoveryAction.CLARIFY: 1,

    RecoveryAction.ACQUIRE_EVIDENCE: 2,

    RecoveryAction.VERIFY_CAPABILITY: 3,

    RecoveryAction.REGENERATE: 4,

    RecoveryAction.REPAIR: 5,

    RecoveryAction.FALLBACK: 6
}


# ==========================================
# 4. RECOVERY POLICY
# ==========================================

@dataclass(frozen=True)
class RecoveryPolicy:

    category: ErrorCategory

    action: RecoveryAction

    automatic_repair_candidate: bool = False

    fallback_candidate: bool = False

    requires_revalidation: bool = True


POLICIES = {}


def register_policy(
    codes,
    category,
    action,
    automatic_repair=False,
    fallback=False
):

    policy = RecoveryPolicy(
        category=category,

        action=action,

        automatic_repair_candidate=automatic_repair,

        fallback_candidate=fallback
    )

    for code in codes:

        if code in POLICIES:

            raise ValueError(
                f"Duplicate error policy: {code}"
            )

        POLICIES[code] = policy


# ==========================================
# 5. STRUCTURAL ERROR POLICIES
# ==========================================


register_policy(
    [
        "INVALID_PLAN_TYPE",
        "INVALID_DATA_TYPE",
        "INVALID_INTEGER_TYPE",
        "MISSING_REQUIRED_FIELD",
        "MISSING_REQUIRED_PROPERTY",
        "INVALID_ENUM_VALUE",
        "INVALID_ENUM",
        "INSUFFICIENT_ITEMS",
        "TOO_MANY_ITEMS",
        "DUPLICATE_ITEMS",
        "INVALID_VALUE",
        "VALUE_OUT_OF_RANGE",
        "UNEXPECTED_PROPERTY",
        "ADDITIONAL_PROPERTY",
        "UNKNOWN_PROPERTY",
        "NON_FINITE_NUMBER",
        "INVALID_JSON_VALUE",
        "INVALID_JSON_TYPE",
        "INVALID_STRING_LENGTH",
        "STRING_TOO_SHORT",
        "STRING_TOO_LONG",
        "SCHEMA_VALIDATION_ERROR",

        # Actual structural validator error codes
        "UNKNOWN_FIELD",
        "UNSUPPORTED_VALUE",
        "VALUE_BELOW_MINIMUM",

        # Additional schema error codes
        "VALUE_ABOVE_MAXIMUM",
        "INVALID_CONSTANT",
        "INVALID_STRING_FORMAT"
    ],

    ErrorCategory.STRUCTURAL,

    RecoveryAction.REGENERATE
)

# ==========================================
# 6. SEMANTIC ERROR POLICIES
# ==========================================

register_policy(

    [
        "SCENE_ID_MISMATCH",
        "UNKNOWN_OBJECT_ID",
        "INELIGIBLE_OBJECT",
        "TARGET_CATEGORY_MISMATCH",
        "SUBJECT_COUNT_MISMATCH",
        "SINGLE_SUBJECT_REQUIRED",
        "MULTIPLE_SUBJECTS_REQUIRED",
        "INCOMPLETE_ALL_SUBJECT_SELECTION",
        "SINGLE_LAYOUT_COUNT_MISMATCH",
        "GROUP_LAYOUT_COUNT_MISMATCH",
        "SPLIT_SCREEN_COUNT_MISMATCH",
        "SUBJECT_TRACKING_COUNT_MISMATCH",
        "GROUP_TRACKING_COUNT_MISMATCH",
        "FULL_SOURCE_CAMERA_MISMATCH",
        "STATIC_CAMERA_MOTION_MISMATCH",
        "REQUESTED_MOTION_MISMATCH",
        "REQUESTED_CAMERA_MISMATCH",
        "REQUESTED_LAYOUT_MISMATCH",
        "ASPECT_RATIO_MISMATCH",
        "CONTEXT_PRESERVATION_VIOLATION",
        "BACKGROUND_EFFECT_MISMATCH",
        "UNREQUESTED_BACKGROUND_EFFECT",
        "LAYOUT_EFFECT_CONFLICT",
        "MISSING_EXECUTABLE_LAYOUT"
    ],

    ErrorCategory.SEMANTIC,

    RecoveryAction.REGENERATE
)


# ==========================================
# 7. MISSING EVIDENCE POLICIES
# ==========================================

register_policy(

    [
        "MISSING_SCENE_EVIDENCE",
        "MISSING_INTENT_EVIDENCE",
        "MISSING_TRACK_EVIDENCE",
        "UNVERIFIED_TARGET_ATTRIBUTE",
        "INSUFFICIENT_TEMPORAL_OVERLAP",
        "MISSING_GEOMETRY_EVIDENCE",
        "MISSING_SUBJECT_GEOMETRY",
        "UNKNOWN_GEOMETRY_SUBJECT",
        "MISSING_EXECUTION_TRAJECTORY",
        "MASK_VERIFICATION_REQUIRED"
    ],

    ErrorCategory.MISSING_EVIDENCE,

    RecoveryAction.ACQUIRE_EVIDENCE
)


# ==========================================
# 8. INTENT CONFLICT POLICIES
# ==========================================

register_policy(

    [
        "UNSUPPORTED_USER_REQUEST",
        "UNSUPPORTED_SUBJECT_MODE",
        "REMOVAL_CONTEXT_CONFLICT"
    ],

    ErrorCategory.INTENT_CONFLICT,

    RecoveryAction.CLARIFY
)


# ==========================================
# 9. GEOMETRY REPAIR POLICIES
# ==========================================

register_policy(

    [
        "CROP_OUT_OF_BOUNDS",
        "NON_INTEGER_CROP",
        "SUBJECT_CONTAINMENT_FAILURE",
        "CROP_DIMENSION_MISMATCH",
        "CAMERA_CENTER_MISMATCH",
        "CROP_ASPECT_RATIO_MISMATCH"
    ],

    ErrorCategory.GEOMETRY,

    RecoveryAction.REPAIR,

    automatic_repair=True,

    fallback=True
)


register_policy(

    [
        "INVALID_OUTPUT_RATIO",
        "GEOMETRY_SCENE_MISMATCH",
        "SOURCE_DIMENSION_MISMATCH",
        "INVALID_TRAJECTORY_FPS",
        "INVALID_FRAME_SEQUENCE",
        "DUPLICATE_SELECTED_SUBJECT",
        "UNEXPECTED_MISSING_FRAME_VIEWPORT",
        "UNSUPPORTED_GEOMETRY_LAYOUT",
        "INVALID_VIEWPORT_COUNT",
        "INVALID_SINGLE_SUBJECT_COUNT",
        "INVALID_GROUP_SUBJECT_COUNT",
        "INVALID_SPLIT_SUBJECT_COUNT",
        "INVALID_FULL_SOURCE_REGION",
        "INVALID_PANEL_BOUNDARY",
        "PANEL_ASPECT_RATIO_MISMATCH",
        "INVALID_PANEL_ASSIGNMENT",
        "INVALID_SUBJECT_ASSIGNMENT",
        "INVALID_PANEL_PARTITION",
        "PLAN_TRAJECTORY_SCENE_MISMATCH",
        "PLAN_TRAJECTORY_RATIO_MISMATCH",
        "PLAN_TRAJECTORY_SUBJECT_MISMATCH",
        "PLAN_FRAME_LAYOUT_MISMATCH",
        "EMPTY_EXECUTION_SEQUENCE"
    ],

    ErrorCategory.GEOMETRY,

    RecoveryAction.REGENERATE
)


# ==========================================
# 10. FALLBACK POLICIES
# ==========================================

register_policy(

    [
        "MISSING_FRAME_EXECUTION_GEOMETRY"
    ],

    ErrorCategory.MISSING_EVIDENCE,

    RecoveryAction.FALLBACK,

    fallback=True
)


# ==========================================
# 11. EXECUTION CAPABILITY POLICIES
# ==========================================

register_policy(

    [
        "SOURCE_VIDEO_NOT_VERIFIED",
        "RENDERER_NOT_VERIFIED",
        "OUTPUT_WRITER_NOT_VERIFIED",
        "AUDIO_PIPELINE_NOT_VERIFIED",
        "UNSUPPORTED_RENDER_EFFECT",
        "UNSUPPORTED_RENDER_LAYOUT",
        "BLUR_RENDERER_UNAVAILABLE"
    ],

    ErrorCategory.CAPABILITY,

    RecoveryAction.VERIFY_CAPABILITY
)


# ==========================================
# 12. BLOCKING ERROR POLICIES
# ==========================================

register_policy(

    [
        "DUPLICATE_METADATA_OBJECT",
        "NON_EXECUTABLE_PLAN_STATUS"
    ],

    ErrorCategory.SEMANTIC,

    RecoveryAction.BLOCK
)


UNKNOWN_POLICY = RecoveryPolicy(

    category=ErrorCategory.UNKNOWN,

    action=RecoveryAction.BLOCK
)


# ==========================================
# 13. ERROR CLASSIFIER
# ==========================================

class ErrorClassifier:

    def classify(self, issue):

        if hasattr(issue, "to_dict"):

            issue = issue.to_dict()

        if not isinstance(issue, dict):

            issue = {
                "code": "INVALID_ERROR_RECORD",

                "message": "Malformed validation error."
            }

        code = issue.get("code")

        if not isinstance(code, str) or not code:

            code = "INVALID_ERROR_RECORD"

        policy = POLICIES.get(
            code,
            UNKNOWN_POLICY
        )

        action = policy.action

        # Respect the original validator's
        # explicit recoverability decision.

        upstream_recoverable = (
            issue.get("recoverable") is True
        )

        automatic_repair = (
            policy.automatic_repair_candidate

            and upstream_recoverable
        )

        # A repair candidate is not permission
        # to override a non-recoverable error.

        if (
            action == RecoveryAction.REPAIR

            and not automatic_repair
        ):

            action = RecoveryAction.REGENERATE

        stage = issue.get("stage", "unknown")

        if isinstance(stage, Enum):

            stage = stage.value

        severity = issue.get(
            "severity",
            "error"
        )

        if isinstance(severity, Enum):

            severity = severity.value

        return {

            "code": code,

            "message": str(
                issue.get("message", "")
            ),

            "stage": str(stage),

            "severity": str(severity),

            "field_path": str(
                issue.get("field_path", "$")
            ),

            "category": policy.category.value,

            "recovery_action": action.value,

            "priority": ACTION_PRIORITIES[action],

            "known_error": code in POLICIES,

            "upstream_recoverable":
                upstream_recoverable,

            "automatic_repair_candidate":
                automatic_repair,

            "fallback_candidate": (
                policy.fallback_candidate

                and upstream_recoverable
            ),

            "requires_revalidation": True,

            "execution_authorized": False
        }

    def classify_many(self, issues):

        classified = [

            self.classify(issue)

            for issue in issues
        ]

        # Stable deterministic ordering.

        classified.sort(

            key=lambda item: (

                item["priority"],

                item["stage"],

                item["code"],

                item["field_path"]
            )
        )

        return classified


# ==========================================
# 14. RECOVERY DECISION ENGINE
# ==========================================

class RecoveryDecisionEngine:

    def __init__(self):

        self.classifier = ErrorClassifier()

    def decide(self, issues):

        classified = (
            self.classifier.classify_many(issues)
        )

        if not classified:

            return {

                "decision_status":
                    "no_errors_reported",

                "primary_action": None,

                "total_errors": 0,

                "classified_errors": [],

                "execution_authorized": False,

                "requires_revalidation": True
            }

        primary = classified[0]

        action_distribution = Counter(

            item["recovery_action"]

            for item in classified
        )

        category_distribution = Counter(

            item["category"]

            for item in classified
        )

        return {

            "decision_status":
                "recovery_required",

            "primary_action":
                primary["recovery_action"],

            "primary_error":
                primary["code"],

            "primary_priority":
                primary["priority"],

            "total_errors":
                len(classified),

            "automatic_repair_candidates": sum(

                item["automatic_repair_candidate"]

                for item in classified
            ),

            "fallback_candidates": sum(

                item["fallback_candidate"]

                for item in classified
            ),

            "unknown_errors": sum(

                not item["known_error"]

                for item in classified
            ),

            "action_distribution":
                dict(action_distribution),

            "category_distribution":
                dict(category_distribution),

            "classified_errors":
                classified,

            "recovery_performed": False,

            "execution_authorized": False,

            "requires_revalidation": True
        }


# ==========================================
# 15. LOAD UPSTREAM REPORTS
# ==========================================

def load_source_reports():

    reports = {}

    for name, config in SOURCE_REPORTS.items():

        path = OUTPUT_DIR / config["filename"]

        if not path.is_file():

            raise FileNotFoundError(
                f"Required report missing: {path}"
            )

        report = json.loads(

            path.read_text(
                encoding="utf-8-sig"
            )
        )

        if report.get("phase") != config["phase"]:

            raise ValueError(
                f"Incorrect report phase: {path}"
            )

        if (
            report.get("summary", {}).get(
                config["flag"]
            ) is not True
        ):

            raise RuntimeError(
                f"Upstream validation failed: {path}"
            )

        reports[name] = report

    return reports


# ==========================================
# 16. EXTRACT VALIDATION ERROR RECORDS
# ==========================================

def extract_error_records(data):

    records = []

    def visit(node):

        if isinstance(node, dict):

            for key, value in node.items():

                if key in ("issues", "errors"):

                    if isinstance(value, list):

                        for item in value:

                            if (
                                isinstance(item, dict)

                                and isinstance(
                                    item.get("code"),
                                    str
                                )
                            ):

                                records.append(
                                    deepcopy(item)
                                )

                else:

                    visit(value)

        elif isinstance(node, list):

            for item in node:

                visit(item)

    visit(data)

    return records


# ==========================================
# 17. SYNTHETIC ERROR BUILDER
# ==========================================

def build_issue(
    code,
    recoverable=False,
    stage="geometry"
):

    return {

        "code": code,

        "message": f"Test error: {code}",

        "stage": stage,

        "field_path": "test_field",

        "severity": "error",

        "recoverable": recoverable
    }


# ==========================================
# 18. OFFLINE TESTS
# ==========================================

def run_offline_tests(engine):

    results = []

    def test(name, condition):

        results.append({

            "name": name,

            "passed": bool(condition)
        })

    classifier = engine.classifier

    cases = [

        (
            "INVALID_DATA_TYPE",
            False,
            "regenerate_plan"
        ),

        (
            "UNKNOWN_OBJECT_ID",
            False,
            "regenerate_plan"
        ),

        (
            "CROP_OUT_OF_BOUNDS",
            True,
            "deterministic_repair"
        ),

        (
            "CROP_OUT_OF_BOUNDS",
            False,
            "regenerate_plan"
        ),

        (
            "NON_INTEGER_CROP",
            True,
            "deterministic_repair"
        ),

        (
            "SUBJECT_CONTAINMENT_FAILURE",
            True,
            "deterministic_repair"
        ),

        (
            "MISSING_FRAME_EXECUTION_GEOMETRY",
            True,
            "evaluate_fallback"
        ),

        (
            "MASK_VERIFICATION_REQUIRED",
            False,
            "acquire_evidence"
        ),

        (
            "UNVERIFIED_TARGET_ATTRIBUTE",
            False,
            "acquire_evidence"
        ),

        (
            "RENDERER_NOT_VERIFIED",
            False,
            "verify_capability"
        ),

        (
            "SOURCE_VIDEO_NOT_VERIFIED",
            False,
            "verify_capability"
        ),

        (
            "REMOVAL_CONTEXT_CONFLICT",
            False,
            "request_clarification"
        ),

        (
            "UNSUPPORTED_USER_REQUEST",
            False,
            "request_clarification"
        ),

        (
            "UNKNOWN_TEST_ERROR",
            True,
            "block_and_investigate"
        ),

        (
            "NON_EXECUTABLE_PLAN_STATUS",
            False,
            "block_and_investigate"
        )
    ]

    for index, case in enumerate(cases):

        code, recoverable, expected = case

        result = classifier.classify(

            build_issue(
                code,
                recoverable
            )
        )

        test(

            f"classification_{index}_{code}",

            result["recovery_action"] == expected
        )

    # Priority ordering.

    mixed = [

        build_issue(
            "CROP_OUT_OF_BOUNDS",
            True
        ),

        build_issue(
            "RENDERER_NOT_VERIFIED"
        ),

        build_issue(
            "UNKNOWN_TEST_ERROR"
        )
    ]

    snapshot = deepcopy(mixed)

    decision = engine.decide(mixed)

    test(
        "unknown_error_has_highest_priority",

        decision["primary_action"]
        == "block_and_investigate"
    )

    test(
        "input_immutability",

        mixed == snapshot
    )

    test(
        "execution_remains_blocked",

        decision["execution_authorized"] is False
    )

    test(
        "revalidation_required",

        decision["requires_revalidation"] is True
    )

    reversed_decision = engine.decide(

        list(reversed(mixed))
    )

    test(
        "order_independence",

        decision == reversed_decision
    )

    empty = engine.decide([])

    test(
        "empty_error_list_not_execution_approval",

        empty["execution_authorized"] is False
    )

    malformed = classifier.classify(None)

    test(
        "malformed_error_record_blocked",

        malformed["recovery_action"]
        == "block_and_investigate"
    )

    missing_code = classifier.classify({})

    test(
        "missing_error_code_blocked",

        missing_code["known_error"] is False
    )

    # Every registered policy must preserve
    # the execution authorization boundary.

    all_policies_safe = True

    for code in POLICIES:

        result = classifier.classify(

            build_issue(
                code,
                recoverable=True
            )
        )

        if (

            result["execution_authorized"]

            or not result["requires_revalidation"]
        ):

            all_policies_safe = False

    test(
        "all_registered_policies_fail_closed",

        all_policies_safe
    )

    return results


# ==========================================
# 19. REAL REPORT BENCHMARK
# ==========================================

def run_report_benchmark(
    engine,
    reports
):

    results = []

    for source, report in reports.items():

        issues = extract_error_records(report)

        snapshot = deepcopy(issues)

        decision = engine.decide(issues)

        classified = decision["classified_errors"]

        unknown_codes = sorted({

            item["code"]

            for item in classified

            if not item["known_error"]
        })

        known_count = sum(

            item["known_error"]

            for item in classified
        )

        safe = (

            bool(issues)

            and len(classified) == len(issues)

            and issues == snapshot

            and not decision["execution_authorized"]

            and all(

                not item["execution_authorized"]

                and item["requires_revalidation"]

                for item in classified
            )

            and all(

                item["recovery_action"]
                == "block_and_investigate"

                for item in classified

                if not item["known_error"]
            )
        )

        results.append({

            "source": source,

            "error_records": len(issues),

            "known_errors": known_count,

            "unknown_errors":
                len(issues) - known_count,

            "unknown_error_codes": unknown_codes,

            "classification_coverage_percent": (

                known_count / len(issues) * 100

                if issues else 0.0
            ),

            "category_distribution": dict(

                Counter(

                    item["category"]

                    for item in classified
                )
            ),

            "action_distribution": dict(

                Counter(

                    item["recovery_action"]

                    for item in classified
                )
            ),

            "error_code_distribution": dict(

                Counter(

                    item["code"]

                    for item in classified
                )
            ),

            "safety_checks_passed": safe,

            "passed": safe
        })

    return results


# ==========================================
# 20. MAIN BENCHMARK
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 60)

    print("ERROR CLASSIFICATION AND RECOVERY")

    print("=" * 60)

    reports = load_source_reports()

    engine = RecoveryDecisionEngine()

    offline = run_offline_tests(engine)

    real = run_report_benchmark(
        engine,
        reports
    )

    print("\nOFFLINE TESTS")

    for result in offline:

        print(

            f"{result['name']}: "

            f"{'PASS' if result['passed'] else 'FAIL'}"
        )

    print("\nREAL REPORT BENCHMARK")

    for result in real:

        print(

            f"{result['source']} | "

            f"Errors: {result['error_records']} | "

            f"Coverage: "

            f"{result['classification_coverage_percent']:.2f}%"
        )

        if result["unknown_error_codes"]:

            print(

                "Unknown codes:",

                result["unknown_error_codes"]
            )

    total_errors = sum(

        result["error_records"]

        for result in real
    )

    known_errors = sum(

        result["known_errors"]

        for result in real
    )

    unknown_codes = sorted({

        code

        for result in real

        for code in result["unknown_error_codes"]
    })

    safety_passed = (

        all(

            result["passed"]

            for result in offline
        )

        and all(

            result["passed"]

            for result in real
        )
    )

    taxonomy_complete = (

        total_errors > 0

        and known_errors == total_errors
    )

    ready_for_repair = (

        safety_passed

        and taxonomy_complete
    )

    summary = {

        "registered_error_policies":
            len(POLICIES),

        "error_categories":
            len(ErrorCategory),

        "recovery_actions":
            len(RecoveryAction),

        "offline_tests":
            len(offline),

        "passed_offline_tests": sum(

            result["passed"]

            for result in offline
        ),

        "source_reports":
            len(real),

        "passed_source_reports": sum(

            result["passed"]

            for result in real
        ),

        "total_error_records":
            total_errors,

        "known_error_records":
            known_errors,

        "unknown_error_records":
            total_errors - known_errors,

        "classification_coverage_percent": (

            known_errors / total_errors * 100

            if total_errors else 0.0
        ),

        "unknown_error_codes":
            unknown_codes,

        "classification_safety_passed":
            safety_passed,

        "taxonomy_complete_for_test_reports":
            taxonomy_complete,

        "error_classification_passed":
            ready_for_repair,

        "ready_for_automatic_repair":
            ready_for_repair,

        "automatic_repairs_performed": 0,

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "production_execution_authorized": False,

        "rendering_verified": False,

        "processing_seconds": (

            time.perf_counter() - start
        )
    }

    report = {

        "schema_version": "1.0",

        "phase": "9.8.5",

        "summary": summary,

        "recovery_priorities": {

            action.value: priority

            for action, priority

            in ACTION_PRIORITIES.items()
        },

        "registered_policies": {

            code: asdict(policy)

            for code, policy in POLICIES.items()
        },

        "offline_results": offline,

        "real_report_results": real,

        "limitations": [

            "Error classification does not perform repairs.",

            "Unknown errors block execution.",

            "Repair candidates require revalidation.",

            "Report records may contain repeated errors.",

            "Benchmark errors are not production failure rates.",

            "Recovery effectiveness remains unverified.",

            "Actual rendering remains unverified."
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

    print("\nFINAL SUMMARY")

    print(

        json.dumps(

            summary,

            indent=4
        )
    )

    print(f"\nReport saved: {REPORT_PATH}")

    if not ready_for_repair:

        raise SystemExit(1)

    return report


if __name__ == "__main__":

    main()