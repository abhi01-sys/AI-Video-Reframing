import json
import math
import time

from copy import deepcopy
from pathlib import Path
from jsonschema import Draft202012Validator

from .plan_schema import PLAN_SCHEMA

from .validation_controller import (
    ValidationController,
    ValidationContext,
    ValidationStage,
    ValidationStatus,
    ValidationIssue,
    StageResult,
    Severity
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

REPORT_PATH = Path(
    "output/structural_validation_test.json"
)

UPSTREAM_PATH = Path(
    "output/validation_architecture_test.json"
)

STAGE = ValidationStage.STRUCTURAL


ERROR_CODES = {
    "required": "MISSING_REQUIRED_FIELD",
    "type": "INVALID_DATA_TYPE",
    "enum": "UNSUPPORTED_VALUE",
    "const": "INVALID_CONSTANT",
    "additionalProperties": "UNKNOWN_FIELD",
    "minimum": "VALUE_BELOW_MINIMUM",
    "maximum": "VALUE_ABOVE_MAXIMUM",
    "minItems": "INSUFFICIENT_ITEMS",
    "maxItems": "TOO_MANY_ITEMS",
    "uniqueItems": "DUPLICATE_ITEMS",
    "minLength": "STRING_TOO_SHORT",
    "maxLength": "STRING_TOO_LONG",
    "pattern": "INVALID_STRING_FORMAT"
}


# ==========================================
# 2. FIELD PATH FORMATTER
# ==========================================

def format_field_path(path):

    result = ""

    for item in path:

        if isinstance(item, int):

            result += f"[{item}]"

        else:

            if result:
                result += "."

            result += str(item)

    return result or "$"


# ==========================================
# 3. STRICT JSON VALIDATION
# ==========================================

def find_invalid_json_values(value, path=()):

    issues = []

    if isinstance(value, dict):

        for key, item in value.items():

            if not isinstance(key, str):

                issues.append(
                    ValidationIssue(
                        code="INVALID_JSON_KEY",
                        message="JSON keys must be strings.",
                        stage=STAGE,
                        field_path=format_field_path(path)
                    )
                )

            issues.extend(
                find_invalid_json_values(
                    item,
                    path + (str(key),)
                )
            )

    elif isinstance(value, list):

        for index, item in enumerate(value):

            issues.extend(
                find_invalid_json_values(
                    item,
                    path + (index,)
                )
            )

    elif type(value) is float:

        if not math.isfinite(value):

            issues.append(
                ValidationIssue(
                    code="NON_FINITE_NUMBER",
                    message="NaN and infinity are invalid JSON.",
                    stage=STAGE,
                    field_path=format_field_path(path)
                )
            )

    elif value is None:

        pass

    elif type(value) not in (str, int, bool):

        issues.append(
            ValidationIssue(
                code="INVALID_JSON_VALUE",
                message=(
                    f"Unsupported Python type: "
                    f"{type(value).__name__}"
                ),
                stage=STAGE,
                field_path=format_field_path(path)
            )
        )

    return issues


# ==========================================
# 4. SCHEMA ERROR CONVERSION
# ==========================================

def convert_schema_error(error):

    rule = error.validator

    field_path = format_field_path(
        error.absolute_path
    )

    code = ERROR_CODES.get(
        rule,
        "SCHEMA_CONSTRAINT_VIOLATION"
    )

    return ValidationIssue(
        code=code,
        message=error.message,
        stage=STAGE,
        field_path=field_path,
        severity=Severity.ERROR,
        recoverable=False
    )


# ==========================================
# 5. STRUCTURAL VALIDATOR
# ==========================================

class StructuralPlanValidator:

    def __init__(self, schema=None):

        self.schema = deepcopy(
            PLAN_SCHEMA if schema is None else schema
        )

        # Verify that the schema itself is valid.
        Draft202012Validator.check_schema(
            self.schema
        )

        self.validator = Draft202012Validator(
            self.schema
        )

    def validate(self, plan, context=None):

        start = time.perf_counter()

        issues = []

        checks_performed = 1

        # Check 1: Root object type
        if not isinstance(plan, dict):

            issues.append(
                ValidationIssue(
                    code="INVALID_PLAN_TYPE",
                    message="Plan must be a JSON object.",
                    stage=STAGE,
                    field_path="$"
                )
            )

        else:

            # Check 2: Strict JSON compatibility
            checks_performed += 1

            issues.extend(
                find_invalid_json_values(plan)
            )

            if not issues:

                # Check 3: JSON Schema validation
                checks_performed += 1

                schema_errors = sorted(
                    self.validator.iter_errors(plan),

                    key=lambda error: (
                        format_field_path(
                            error.absolute_path
                        ),
                        str(error.validator),
                        error.message
                    )
                )

                issues.extend(
                    convert_schema_error(error)

                    for error in schema_errors
                )

                # Check 4: Strict integer representation
                checks_performed += 1

                scene_id = plan.get("scene_id")

                if (
                        scene_id is not None
                        and type(scene_id) is not int
                        and not any(
                    issue.field_path == "scene_id"
                    and issue.code == "INVALID_DATA_TYPE"
                    for issue in issues
                )
                ):
                    issues.append(
                        ValidationIssue(
                            code="INVALID_INTEGER_TYPE",
                            message=(
                                "scene_id must use an "
                                "integer representation."
                            ),
                            stage=STAGE,
                            field_path="scene_id"
                        )
                    )

                # Check 5: Conditional subject requirement
                checks_performed += 1

                selected_objects = plan.get(
                    "selected_objects"
                )

                plan_status = plan.get("status")

                layout = plan.get("layout")

                if (
                        plan_status in ("planned", "fallback")
                        and layout in (
                        "single_subject",
                        "multi_subject",
                        "split_screen"
                )
                        and isinstance(selected_objects, list)
                        and len(selected_objects) == 0
                        and not any(
                    issue.code == "INSUFFICIENT_ITEMS"
                    and issue.field_path == "selected_objects"
                    for issue in issues
                )
                ):
                    issues.append(
                        ValidationIssue(
                            code="INSUFFICIENT_ITEMS",

                            message=(
                                "Subject-based executable plans "
                                "require at least one selected object."
                            ),

                            stage=STAGE,

                            field_path="selected_objects",

                            severity=Severity.ERROR,

                            recoverable=False
                        )
                    )

        status = (
            ValidationStatus.FAILED
            if issues
            else ValidationStatus.PASSED
        )

        return StageResult(
            stage=STAGE,

            status=status,

            issues=issues,

            checks_performed=checks_performed,

            processing_seconds=(
                    time.perf_counter() - start
            ),

            message=(
                "Structural validation passed."
                if not issues
                else "Structural validation failed."
            )
        )

    def __call__(self, plan, context):

        return self.validate(plan, context)


# ==========================================
# 6. VALID BASELINE PLAN
# ==========================================

def build_valid_plan():

    return {
        "scene_id": 1,

        "layout": "single_subject",

        "selected_objects": ["S1_ID2"],

        "camera_strategy": "subject_tracking",

        "camera_motion": "smooth",

        "background_effect": "none",

        "aspect_ratio": "9:16",

        "status": "planned",

        "reason": "Track the selected subject.",

        "warnings": []
    }


# ==========================================
# 7. BUILD TEST CASES
# ==========================================

def build_test_cases():

    baseline = build_valid_plan()

    cases = []

    def add_case(
        name,
        plan,
        expected_valid,
        expected_code=None
    ):

        cases.append({
            "name": name,
            "plan": plan,
            "expected_valid": expected_valid,
            "expected_code": expected_code
        })

    def modify(
        name,
        field,
        value,
        expected_valid=False,
        expected_code=None
    ):

        plan = deepcopy(baseline)

        plan[field] = value

        add_case(
            name,
            plan,
            expected_valid,
            expected_code
        )

    # Valid baseline.

    add_case(
        "valid_baseline",
        deepcopy(baseline),
        True
    )

    # Missing required fields.

    for field in PLAN_SCHEMA["required"]:

        plan = deepcopy(baseline)

        plan.pop(field, None)

        add_case(
            f"missing_{field}",
            plan,
            False,
            "MISSING_REQUIRED_FIELD"
        )

    # Scene ID constraints.

    modify(
        "scene_id_string",
        "scene_id",
        "1",
        expected_code="INVALID_DATA_TYPE"
    )

    modify(
        "scene_id_zero",
        "scene_id",
        0,
        expected_code="VALUE_BELOW_MINIMUM"
    )

    modify(
        "scene_id_negative",
        "scene_id",
        -1,
        expected_code="VALUE_BELOW_MINIMUM"
    )

    modify(
        "scene_id_boolean",
        "scene_id",
        True,
        expected_code="INVALID_DATA_TYPE"
    )

    modify(
        "scene_id_float",
        "scene_id",
        1.0,
        expected_code="INVALID_INTEGER_TYPE"
    )

    # Selected object constraints.

    modify(
        "objects_as_string",
        "selected_objects",
        "S1_ID2",
        expected_code="INVALID_DATA_TYPE"
    )

    modify(
        "empty_objects",
        "selected_objects",
        [],
        expected_code="INSUFFICIENT_ITEMS"
    )

    modify(
        "duplicate_objects",
        "selected_objects",
        ["S1_ID2", "S1_ID2"],
        expected_code="DUPLICATE_ITEMS"
    )

    modify(
        "numeric_object_id",
        "selected_objects",
        [123],
        expected_code="INVALID_DATA_TYPE"
    )

    modify(
        "null_objects",
        "selected_objects",
        None,
        expected_code="INVALID_DATA_TYPE"
    )

    # Unsupported enum values.

    invalid_enums = {
        "layout": "random_layout",
        "camera_strategy": "random_camera",
        "camera_motion": "random_motion",
        "background_effect": "random_effect",
        "aspect_ratio": "5:9",
        "status": "random_status"
    }

    for field, value in invalid_enums.items():

        modify(
            f"invalid_{field}",
            field,
            value,
            expected_code="UNSUPPORTED_VALUE"
        )

    # Reason constraints.

    modify(
        "empty_reason",
        "reason",
        "",
        expected_code="STRING_TOO_SHORT"
    )

    modify(
        "long_reason",
        "reason",
        "x" * 501,
        expected_code="STRING_TOO_LONG"
    )

    modify(
        "numeric_reason",
        "reason",
        123,
        expected_code="INVALID_DATA_TYPE"
    )

    # Warning constraints.

    modify(
        "warnings_as_string",
        "warnings",
        "Warning",
        expected_code="INVALID_DATA_TYPE"
    )

    modify(
        "duplicate_warnings",
        "warnings",
        ["Warning", "Warning"],
        expected_code="DUPLICATE_ITEMS"
    )

    modify(
        "too_many_warnings",
        "warnings",
        [f"Warning {i}" for i in range(11)],
        expected_code="TOO_MANY_ITEMS"
    )

    modify(
        "empty_warning",
        "warnings",
        [""],
        expected_code="STRING_TOO_SHORT"
    )

    # Additional property.

    modify(
        "unknown_property",
        "unexpected_field",
        "value",
        expected_code="UNKNOWN_FIELD"
    )

    # Invalid JSON values.

    modify(
        "nan_value",
        "scene_id",
        float("nan"),
        expected_code="NON_FINITE_NUMBER"
    )

    modify(
        "infinite_value",
        "scene_id",
        float("inf"),
        expected_code="NON_FINITE_NUMBER"
    )

    modify(
        "tuple_objects",
        "selected_objects",
        ("S1_ID2",),
        expected_code="INVALID_JSON_VALUE"
    )

    # Invalid root types.

    for name, value in [
        ("null_plan", None),
        ("array_plan", []),
        ("string_plan", "invalid"),
        ("numeric_plan", 123)
    ]:

        add_case(
            name,
            value,
            False,
            "INVALID_PLAN_TYPE"
        )

    # Supported aspect ratios.

    for ratio in ("9:16", "16:9", "1:1", "4:5"):

        modify(
            f"valid_ratio_{ratio}",
            "aspect_ratio",
            ratio,
            expected_valid=True
        )

    # Structurally valid but potentially
    # semantically invalid plans.

    modify(
        "unknown_object_semantic_boundary",
        "selected_objects",
        ["UNKNOWN_OBJECT"],
        expected_valid=True
    )

    modify(
        "unknown_scene_semantic_boundary",
        "scene_id",
        99999,
        expected_valid=True
    )

    return cases


# ==========================================
# 8. EXECUTE OFFLINE TESTS
# ==========================================

def run_offline_tests(validator):

    results = []

    for case in build_test_cases():

        result = validator.validate(
            case["plan"]
        )

        actual_valid = (
            result.status
            == ValidationStatus.PASSED
        )

        error_codes = [
            issue.code
            for issue in result.errors
        ]

        status_matches = (
            actual_valid == case["expected_valid"]
        )

        expected_code = case["expected_code"]

        code_matches = (
            expected_code is None
            or expected_code in error_codes
        )

        passed = status_matches and code_matches

        results.append({
            "name": case["name"],

            "expected_valid":
                case["expected_valid"],

            "actual_valid": actual_valid,

            "expected_error_code": expected_code,

            "actual_error_codes": error_codes,

            "status_matches": status_matches,

            "error_code_matches": code_matches,

            "passed": passed,

            "validation": result.to_dict()
        })

    return results


# ==========================================
# 9. CONTROLLER INTEGRATION TESTS
# ==========================================

def run_integration_tests(validator):

    tests = {}

    controller = ValidationController()

    controller.register_validator(
        ValidationStage.STRUCTURAL,
        validator
    )

    context = ValidationContext()

    valid_plan = build_valid_plan()

    original_plan = deepcopy(valid_plan)

    original_context = deepcopy(context)

    # Valid structure, remaining stages pending.

    valid_result = controller.validate(
        valid_plan,
        context
    )

    tests["structural_stage_passed"] = (
        valid_result["passed_stages"] == 1
    )

    tests["semantic_stage_pending"] = (
        valid_result["blocked_by"] == "semantic"
        and valid_result["pending_stages"] == 1
    )

    tests["downstream_stages_skipped"] = (
        valid_result["skipped_stages"] == 2
    )

    tests["incomplete_gate_blocked"] = (
        not valid_result["validation_gate_passed"]
    )

    tests["execution_not_authorized"] = (
        not valid_result["execution_authorized"]
    )

    # Invalid structure.

    invalid_plan = deepcopy(valid_plan)

    invalid_plan["aspect_ratio"] = "5:9"

    invalid_result = controller.validate(
        invalid_plan,
        context
    )

    tests["invalid_structure_rejected"] = (
        invalid_result["overall_status"]
        == "rejected"
    )

    tests["blocked_at_structural_stage"] = (
        invalid_result["blocked_by"]
        == "structural"
    )

    tests["invalid_plan_skips_three_stages"] = (
        invalid_result["skipped_stages"] == 3
    )

    tests["structured_error_propagated"] = (
        any(
            issue["code"] == "UNSUPPORTED_VALUE"

            for issue in invalid_result["errors"]
        )
    )

    # Input immutability.

    tests["original_plan_unchanged"] = (
        valid_plan == original_plan
    )

    tests["original_context_unchanged"] = (
        context == original_context
    )

    # Multiple schema violations.

    multiple_errors = deepcopy(valid_plan)

    multiple_errors["scene_id"] = -1

    multiple_errors["aspect_ratio"] = "5:9"

    multiple_errors["reason"] = ""

    result = validator.validate(multiple_errors)

    tests["multiple_errors_collected"] = (
        len(result.errors) >= 3
    )

    # Report serialization.

    try:

        json.dumps(
            invalid_result,
            allow_nan=False
        )

        tests["json_serialization"] = True

    except (TypeError, ValueError):

        tests["json_serialization"] = False

    return {
        "tests": tests,

        "valid_plan_result": valid_result,

        "invalid_plan_result": invalid_result
    }


# ==========================================
# 10. VERIFY UPSTREAM READINESS
# ==========================================

def verify_upstream():

    if not UPSTREAM_PATH.exists():

        raise FileNotFoundError(
            f"Missing report: {UPSTREAM_PATH}"
        )

    report = json.loads(
        UPSTREAM_PATH.read_text(
            encoding="utf-8-sig"
        )
    )

    if report.get("phase") != "9.8.1":

        raise ValueError(
            "Incorrect upstream report phase."
        )

    summary = report["summary"]

    if (
        summary.get(
            "validation_architecture_passed"
        ) is not True

        or summary.get(
            "ready_for_structural_validation"
        ) is not True
    ):

        raise RuntimeError(
            "Validation architecture has not passed."
        )

    return True


# ==========================================
# 11. MAIN BENCHMARK
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 60)
    print("STRUCTURAL PLAN VALIDATION")
    print("=" * 60)

    upstream_ready = verify_upstream()

    validator = StructuralPlanValidator()

    offline_results = run_offline_tests(
        validator
    )

    integration = run_integration_tests(
        validator
    )

    integration_tests = integration["tests"]

    for result in offline_results:

        status = (
            "PASS"
            if result["passed"]
            else "FAIL"
        )

        print(f"{result['name']}: {status}")

    print("\nINTEGRATION TESTS")

    for name, passed in integration_tests.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    passed_offline = sum(
        result["passed"]
        for result in offline_results
    )

    passed_integration = sum(
        integration_tests.values()
    )

    invalid_cases = [
        result
        for result in offline_results
        if not result["expected_valid"]
    ]

    valid_cases = [
        result
        for result in offline_results
        if result["expected_valid"]
    ]

    rejected_invalid = sum(
        not result["actual_valid"]
        for result in invalid_cases
    )

    accepted_valid = sum(
        result["actual_valid"]
        for result in valid_cases
    )

    passed = (
        passed_offline == len(offline_results)

        and passed_integration
        == len(integration_tests)

        and upstream_ready
    )

    summary = {
        "offline_tests": len(offline_results),

        "passed_offline_tests": passed_offline,

        "integration_tests": len(integration_tests),

        "passed_integration_tests":
            passed_integration,

        "valid_test_cases": len(valid_cases),

        "accepted_valid_cases": accepted_valid,

        "invalid_test_cases": len(invalid_cases),

        "rejected_invalid_cases": rejected_invalid,

        "invalid_plan_rejection_percent": (
            rejected_invalid
            / len(invalid_cases)
            * 100
        ),

        "valid_plan_acceptance_percent": (
            accepted_valid
            / len(valid_cases)
            * 100
        ),

        "production_validators_registered": 1,

        "schema_reused": True,

        "upstream_ready": upstream_ready,

        "production_execution_authorized": False,

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "rendering_verified": False,

        "structural_validation_passed": passed,

        "ready_for_semantic_validation": passed,

        "processing_seconds": (
            time.perf_counter() - start
        )
    }

    report = {
        "schema_version": "1.0",

        "phase": "9.8.2",

        "summary": summary,

        "offline_results": offline_results,

        "integration_results": integration,

        "limitations": [
            "Only structural correctness is evaluated.",

            "Object existence is not verified.",

            "User intent consistency is not verified.",

            "Frame-level geometry is not verified.",

            "Execution remains disabled.",

            "Tests use synthetic scene-level plans."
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

    if not passed:

        raise SystemExit(1)

    return report


if __name__ == "__main__":

    main()