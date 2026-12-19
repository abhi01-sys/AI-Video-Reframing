import json
import time

from copy import deepcopy
from pathlib import Path
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Callable

# ==========================================
# 1. CONFIGURATION
# ==========================================

REPORT_PATH = Path(
    "output/validation_architecture_test.json"
)

READINESS_PATH = Path(
    "output/final_intelligent_layout_report.json"
)

# ==========================================
# 2. VALIDATION STAGES
# ==========================================

class ValidationStage(str, Enum):

    STRUCTURAL = "structural"

    SEMANTIC = "semantic"

    GEOMETRY = "geometry"

    EXECUTION = "execution"

STAGE_ORDER = (
    ValidationStage.STRUCTURAL,
    ValidationStage.SEMANTIC,
    ValidationStage.GEOMETRY,
    ValidationStage.EXECUTION
)

# ==========================================
# 3. VALIDATION STATUS
# ==========================================

class ValidationStatus(str, Enum):

    PASSED = "passed"

    FAILED = "failed"

    PENDING = "pending"

    SKIPPED = "skipped"

class Severity(str, Enum):

    ERROR = "error"

    WARNING = "warning"

# ==========================================
# 4. STANDARD VALIDATION ISSUE
# ==========================================

@dataclass(frozen=True)
class ValidationIssue:

    code: str

    message: str

    stage: ValidationStage

    field_path: str = ""

    severity: Severity = Severity.ERROR

    recoverable: bool = False

# ==========================================
# 5. STAGE VALIDATION RESULT
# ==========================================

@dataclass
class StageResult:

    stage: ValidationStage

    status: ValidationStatus

    issues: list[ValidationIssue] = field(
        default_factory=list
    )

    checks_performed: int = 0

    processing_seconds: float = 0.0

    message: str = ""

    @property
    def errors(self):

        return [
            issue
            for issue in self.issues
            if issue.severity == Severity.ERROR
        ]

    @property
    def warnings(self):

        return [
            issue
            for issue in self.issues
            if issue.severity == Severity.WARNING
        ]

    def to_dict(self):

        result = asdict(self)

        result["error_count"] = len(self.errors)

        result["warning_count"] = len(self.warnings)

        return result

# ==========================================
# 6. VALIDATION CONTEXT
# ==========================================

@dataclass
class ValidationContext:

    user_intent: dict = field(
        default_factory=dict
    )

    scene_metadata: dict = field(
        default_factory=dict
    )

    available_resources: dict = field(
        default_factory=dict
    )

    renderer_capabilities: dict = field(
        default_factory=dict
    )

Validator = Callable[
    [dict, ValidationContext],
    StageResult
]

# ==========================================
# 7. VALIDATION CONTROLLER
# ==========================================

class ValidationController:

    def __init__(self):

        self.validators = {}

    def register_validator(
        self,
        stage: ValidationStage,
        validator: Validator
    ):

        if not isinstance(stage, ValidationStage):

            raise TypeError(
                "Invalid validation stage."
            )

        if not callable(validator):

            raise TypeError(
                "Validator must be callable."
            )

        if stage in self.validators:

            raise ValueError(
                f"Validator already registered: {stage}"
            )

        self.validators[stage] = validator

    def get_registered_stages(self):

        return [
            stage.value

            for stage in STAGE_ORDER

            if stage in self.validators
        ]

    def validate_stage_result(
        self,
        result,
        expected_stage
    ):

        if not isinstance(result, StageResult):

            raise TypeError(
                "Validator must return StageResult."
            )

        if result.stage != expected_stage:

            raise ValueError(
                "Validator returned incorrect stage."
            )

        if not isinstance(
            result.status,
            ValidationStatus
        ):

            raise ValueError(
                "Invalid validation status."
            )

        if result.status not in (
            ValidationStatus.PASSED,
            ValidationStatus.FAILED
        ):

            raise ValueError(
                "Executed validator must pass or fail."
            )

        if (
            type(result.checks_performed) is not int
            or result.checks_performed < 1
        ):

            raise ValueError(
                "Executed validator must perform checks."
            )

        if not isinstance(result.issues, list):

            raise TypeError(
                "Issues must be a list."
            )

        for issue in result.issues:

            if not isinstance(issue, ValidationIssue):

                raise TypeError(
                    "Invalid validation issue."
                )

            if issue.stage != expected_stage:

                raise ValueError(
                    "Issue belongs to incorrect stage."
                )

            if not isinstance(issue.severity, Severity):

                raise ValueError(
                    "Invalid issue severity."
                )

        if (
            result.status == ValidationStatus.PASSED
            and result.errors
        ):

            raise ValueError(
                "Passed validator contains errors."
            )

        if (
            result.status == ValidationStatus.FAILED
            and not result.errors
        ):

            raise ValueError(
                "Failed validator has no error details."
            )

    def execute_validator(
        self,
        stage,
        plan,
        context
    ):

        start = time.perf_counter()

        validator = self.validators.get(stage)

        if validator is None:

            return StageResult(
                stage=stage,
                status=ValidationStatus.PENDING,
                message="Validator not registered."
            )

        try:

            # Protect the original plan and context.
            plan_copy = deepcopy(plan)

            context_copy = deepcopy(context)

            result = validator(
                plan_copy,
                context_copy
            )

            self.validate_stage_result(
                result,
                stage
            )

            if (
                plan_copy != plan
                or context_copy != context
            ):

                raise ValueError(
                    "Validator modified its input."
                )

            result.processing_seconds = (
                time.perf_counter() - start
            )

            return result

        except Exception as error:

            return StageResult(
                stage=stage,

                status=ValidationStatus.FAILED,

                issues=[
                    ValidationIssue(
                        code="VALIDATOR_EXCEPTION",

                        message=(
                            f"{type(error).__name__}: "
                            f"{error}"
                        ),

                        stage=stage,

                        recoverable=False
                    )
                ],

                checks_performed=1,

                processing_seconds=(
                    time.perf_counter() - start
                ),

                message="Validator execution failed."
            )

    def validate(
        self,
        plan: dict,
        context: ValidationContext
    ):

        start = time.perf_counter()

        if not isinstance(plan, dict):

            raise TypeError(
                "Plan must be a dictionary."
            )

        if not isinstance(
            context,
            ValidationContext
        ):

            raise TypeError(
                "Invalid validation context."
            )

        stage_results = []

        blocked_by = None

        for stage in STAGE_ORDER:

            if blocked_by is not None:

                result = StageResult(
                    stage=stage,

                    status=ValidationStatus.SKIPPED,

                    message=(
                        f"Blocked by {blocked_by.value}"
                    )
                )

            else:

                result = self.execute_validator(
                    stage,
                    plan,
                    context
                )

                if (
                    result.status
                    != ValidationStatus.PASSED
                ):

                    blocked_by = stage

            stage_results.append(result)

        errors = [
            asdict(issue)

            for result in stage_results

            for issue in result.errors
        ]

        warnings = [
            asdict(issue)

            for result in stage_results

            for issue in result.warnings
        ]

        validation_passed = all(
            result.status == ValidationStatus.PASSED

            for result in stage_results
        )

        if validation_passed:

            overall_status = "validated"

        elif errors:

            overall_status = "rejected"

        else:

            overall_status = "incomplete"

        return {
            "scene_id": plan.get("scene_id"),

            "overall_status": overall_status,

            "validation_passed": validation_passed,

            "validation_gate_passed":
                validation_passed,

            # Production execution remains disabled
            # until real validators are integrated.
            "execution_authorized": False,

            "registered_stages":
                self.get_registered_stages(),

            "passed_stages": sum(
                result.status
                == ValidationStatus.PASSED

                for result in stage_results
            ),

            "failed_stages": sum(
                result.status
                == ValidationStatus.FAILED

                for result in stage_results
            ),

            "pending_stages": sum(
                result.status
                == ValidationStatus.PENDING

                for result in stage_results
            ),

            "skipped_stages": sum(
                result.status
                == ValidationStatus.SKIPPED

                for result in stage_results
            ),

            "total_checks": sum(
                result.checks_performed

                for result in stage_results
            ),

            "error_count": len(errors),

            "warning_count": len(warnings),

            "blocked_by": (
                blocked_by.value
                if blocked_by is not None
                else None
            ),

            "errors": errors,

            "warnings": warnings,

            "stage_results": [
                result.to_dict()

                for result in stage_results
            ],

            "plan_modified": False,

            "repair_attempted": False,

            "fallback_attempted": False,

            "rendering_verified": False,

            "processing_seconds": (
                time.perf_counter() - start
            )
        }

# ==========================================
# 8. MOCK VALIDATORS
# Architecture testing only
# ==========================================

def make_mock_validator(
    stage,
    status=ValidationStatus.PASSED,
    warning=False
):

    def validator(plan, context):

        issues = []

        if status == ValidationStatus.FAILED:

            issues.append(
                ValidationIssue(
                    code="MOCK_VALIDATION_ERROR",

                    message="Synthetic test failure.",

                    stage=stage,

                    field_path="test_field",

                    recoverable=True
                )
            )

        if warning:

            issues.append(
                ValidationIssue(
                    code="MOCK_WARNING",

                    message="Synthetic warning.",

                    stage=stage,

                    severity=Severity.WARNING
                )
            )

        return StageResult(
            stage=stage,
            status=status,
            issues=issues,
            checks_performed=1
        )

    return validator

def build_mock_controller(
    failing_stage=None,
    warning_stage=None
):

    controller = ValidationController()

    for stage in STAGE_ORDER:

        status = (
            ValidationStatus.FAILED

            if stage == failing_stage

            else ValidationStatus.PASSED
        )

        controller.register_validator(
            stage,

            make_mock_validator(
                stage,
                status,
                warning=(stage == warning_stage)
            )
        )

    return controller

# ==========================================
# 9. OFFLINE ARCHITECTURE TESTS
# ==========================================

def run_offline_tests():

    tests = {}

    plan = {
        "scene_id": 1,
        "selected_objects": ["S1_ID2"],
        "aspect_ratio": "9:16"
    }

    context = ValidationContext(
        user_intent={
            "target_category": "person"
        }
    )

    original_plan = deepcopy(plan)

    original_context = deepcopy(context)

    # Test 1: No validators registered.

    empty = ValidationController()

    result = empty.validate(plan, context)

    tests["empty_controller_blocked"] = (
        not result["validation_gate_passed"]
    )

    tests["missing_validator_pending"] = (
        result["pending_stages"] == 1
    )

    tests["downstream_stages_skipped"] = (
        result["skipped_stages"] == 3
    )

    # Test 2: All mock validators pass.

    controller = build_mock_controller()

    result = controller.validate(plan, context)

    tests["all_mock_stages_passed"] = (
        result["validation_gate_passed"]
    )

    tests["all_four_stages_executed"] = (
        result["passed_stages"] == 4
    )

    tests["total_checks_correct"] = (
        result["total_checks"] == 4
    )

    tests["mock_execution_not_authorized"] = (
        not result["execution_authorized"]
    )

    # Test 3: Failure at each stage.

    for index, stage in enumerate(STAGE_ORDER):

        controller = build_mock_controller(
            failing_stage=stage
        )

        result = controller.validate(
            plan,
            context
        )

        tests[f"{stage.value}_failure_blocked"] = (
            not result["validation_gate_passed"]
        )

        tests[f"{stage.value}_failure_location"] = (
            result["blocked_by"] == stage.value
        )

        tests[f"{stage.value}_skip_count"] = (
            result["skipped_stages"]
            == 3 - index
        )

    # Test 4: Warnings do not block validation.

    controller = build_mock_controller(
        warning_stage=ValidationStage.SEMANTIC
    )

    result = controller.validate(plan, context)

    tests["warning_nonblocking"] = (
        result["validation_gate_passed"]
    )

    tests["warning_recorded"] = (
        result["warning_count"] == 1
    )

    # Test 5: Validator exception.

    def broken_validator(plan, context):

        raise RuntimeError(
            "Synthetic validator crash."
        )

    controller = ValidationController()

    controller.register_validator(
        ValidationStage.STRUCTURAL,
        broken_validator
    )

    result = controller.validate(plan, context)

    tests["exception_blocks_validation"] = (
        not result["validation_gate_passed"]
    )

    tests["exception_recorded"] = (
        result["errors"][0]["code"]
        == "VALIDATOR_EXCEPTION"
    )

    # Test 6: Invalid return type.

    controller = ValidationController()

    controller.register_validator(
        ValidationStage.STRUCTURAL,
        lambda plan, context: True
    )

    result = controller.validate(plan, context)

    tests["invalid_return_type_rejected"] = (
        result["overall_status"] == "rejected"
    )

    # Test 7: Incorrect stage identity.

    controller = ValidationController()

    controller.register_validator(
        ValidationStage.STRUCTURAL,

        make_mock_validator(
            ValidationStage.SEMANTIC
        )
    )

    result = controller.validate(plan, context)

    tests["incorrect_stage_rejected"] = (
        not result["validation_gate_passed"]
    )

    # Test 8: Passed result containing errors.

    def inconsistent_validator(plan, context):

        return StageResult(
            stage=ValidationStage.STRUCTURAL,

            status=ValidationStatus.PASSED,

            issues=[
                ValidationIssue(
                    code="INCONSISTENT_RESULT",

                    message="Unexpected error.",

                    stage=ValidationStage.STRUCTURAL
                )
            ],

            checks_performed=1
        )

    controller = ValidationController()

    controller.register_validator(
        ValidationStage.STRUCTURAL,
        inconsistent_validator
    )

    result = controller.validate(plan, context)

    tests["inconsistent_result_rejected"] = (
        not result["validation_gate_passed"]
    )

    # Test 9: Input mutation protection.

    def mutating_validator(plan, context):

        plan["scene_id"] = 999

        context.user_intent.clear()

        return StageResult(
            stage=ValidationStage.STRUCTURAL,

            status=ValidationStatus.PASSED,

            checks_performed=1
        )

    controller = ValidationController()

    controller.register_validator(
        ValidationStage.STRUCTURAL,
        mutating_validator
    )

    result = controller.validate(plan, context)

    tests["mutation_rejected"] = (
        not result["validation_gate_passed"]
    )

    tests["original_plan_preserved"] = (
        plan == original_plan
    )

    tests["original_context_preserved"] = (
        context == original_context
    )

    # Test 10: Duplicate registration.

    try:

        controller.register_validator(
            ValidationStage.STRUCTURAL,

            make_mock_validator(
                ValidationStage.STRUCTURAL
            )
        )

        tests["duplicate_registration_rejected"] = False

    except ValueError:

        tests["duplicate_registration_rejected"] = True

    # Test 11: JSON serialization.

    try:

        json.dumps(
            result,
            allow_nan=False
        )

        tests["json_serialization"] = True

    except (TypeError, ValueError):

        tests["json_serialization"] = False

    # Test 12: Validator performs no checks.

    controller = ValidationController()

    controller.register_validator(
        ValidationStage.STRUCTURAL,

        lambda plan, context: StageResult(
            stage=ValidationStage.STRUCTURAL,

            status=ValidationStatus.PASSED,

            checks_performed=0
        )
    )

    result = controller.validate(plan, context)

    tests["zero_check_validator_rejected"] = (
        not result["validation_gate_passed"]
    )

    return tests

# ==========================================
# 10. PREVIOUS PHASE READINESS
# ==========================================

def verify_previous_phase():

    if not READINESS_PATH.exists():

        raise FileNotFoundError(
            f"Missing report: {READINESS_PATH}"
        )

    report = json.loads(
        READINESS_PATH.read_text(
            encoding="utf-8-sig"
        )
    )

    if report.get("phase") != "9.7.8.4":

        raise ValueError(
            "Incorrect upstream report phase."
        )

    summary = report["summary"]

    if (
        summary.get("ready_for_plan_validation")
        is not True

        or summary.get(
            "final_intelligent_layout_report_passed"
        ) is not True
    ):

        raise RuntimeError(
            "Previous phase has not passed."
        )

    return {
        "phase": report["phase"],

        "ready": True,

        "source_reports":
            summary["source_reports"],

        "passed_source_reports":
            summary["passed_source_reports"],

        "rendering_verified":
            summary["rendering_verified"]
    }

# ==========================================
# 11. MAIN BENCHMARK
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 60)
    print("PLAN VALIDATION ARCHITECTURE")
    print("=" * 60)

    readiness = verify_previous_phase()

    tests = run_offline_tests()

    for name, passed in tests.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    plan = {
        "scene_id": 1,

        "selected_objects": ["S1_ID2"],

        "aspect_ratio": "9:16"
    }

    context = ValidationContext()

    production_controller = ValidationController()

    production_result = (
        production_controller.validate(
            plan,
            context
        )
    )

    mock_result = build_mock_controller().validate(
        plan,
        context
    )

    failed_result = build_mock_controller(
        failing_stage=ValidationStage.GEOMETRY
    ).validate(plan, context)

    passed = (
        all(tests.values())

        and not production_result[
            "execution_authorized"
        ]

        and not mock_result[
            "execution_authorized"
        ]
    )

    summary = {
        "validation_stages": len(STAGE_ORDER),

        "offline_tests": len(tests),

        "passed_offline_tests":
            sum(tests.values()),

        "failed_offline_tests":
            len(tests) - sum(tests.values()),

        "previous_phase_ready":
            readiness["ready"],

        "production_validators_registered": 0,

        "mock_validators_tested": 4,

        "production_execution_authorized": False,

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "rendering_verified": False,

        "validation_architecture_passed": passed,

        "ready_for_structural_validation": passed,

        "processing_seconds": (
            time.perf_counter() - start
        )
    }

    report = {
        "schema_version": "1.0",

        "phase": "9.8.1",

        "summary": summary,

        "upstream_readiness": readiness,

        "stage_order": [
            stage.value
            for stage in STAGE_ORDER
        ],

        "offline_tests": tests,

        "example_results": {
            "unconfigured_controller":
                production_result,

            "all_mock_validators_passed":
                mock_result,

            "geometry_failure":
                failed_result
        },

        "limitations": [
            "Validators are synthetic test doubles.",

            "Actual plan correctness is not evaluated.",

            "Production execution remains disabled.",

            "Repair and fallback are not implemented.",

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