import json
import unittest

from enum import Enum
from uuid import uuid4
from copy import deepcopy
from dataclasses import dataclass, field
from time import perf_counter


# --------------------------------------------------
# 1. Execution states
# --------------------------------------------------

class ExecutionStage(str, Enum):

    INITIALIZED = "initialized"
    PLAN_LOADED = "plan_loaded"
    PREFLIGHT_PASSED = "preflight_passed"
    AUTHORIZED = "authorized"
    RENDERING = "rendering"
    OUTPUT_VALIDATED = "output_validated"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


# --------------------------------------------------
# 2. Allowed transitions
# --------------------------------------------------

TRANSITIONS = {
    ExecutionStage.INITIALIZED:
        ExecutionStage.PLAN_LOADED,

    ExecutionStage.PLAN_LOADED:
        ExecutionStage.PREFLIGHT_PASSED,

    ExecutionStage.PREFLIGHT_PASSED:
        ExecutionStage.AUTHORIZED,

    ExecutionStage.AUTHORIZED:
        ExecutionStage.RENDERING,

    ExecutionStage.RENDERING:
        ExecutionStage.OUTPUT_VALIDATED,

    ExecutionStage.OUTPUT_VALIDATED:
        ExecutionStage.COMPLETED
}


TERMINAL_STATES = {
    ExecutionStage.COMPLETED,
    ExecutionStage.FAILED,
    ExecutionStage.CANCELLED
}


class ExecutionStateError(Exception):
    pass


# --------------------------------------------------
# 3. Execution state
# --------------------------------------------------

@dataclass
class ExecutionState:

    instruction: str

    execution_id: str = field(
        default_factory=lambda: str(uuid4()),
        init=False
    )

    _stage: ExecutionStage = field(
        default=ExecutionStage.INITIALIZED,
        init=False
    )

    _artifacts: dict = field(
        default_factory=dict,
        init=False
    )

    _history: list = field(
        default_factory=list,
        init=False
    )

    _started: float = field(
        default_factory=perf_counter,
        init=False
    )

    _finished: float | None = field(
        default=None,
        init=False
    )

    def __post_init__(self):

        if (
            not isinstance(self.instruction, str)
            or not self.instruction.strip()
        ):
            raise ValueError(
                "Instruction must be a non-empty string"
            )

        self._history.append({
            "from": None,
            "to": self.stage.value,
            "elapsed_seconds": 0.0
        })

    @property
    def stage(self):
        return self._stage

    @property
    def is_terminal(self):
        return self.stage in TERMINAL_STATES

    @property
    def artifacts(self):
        return deepcopy(self._artifacts)

    @property
    def history(self):
        return deepcopy(self._history)

    # ----------------------------------------------
    # 4. Internal helpers
    # ----------------------------------------------

    def _snapshot(self, artifact):

        if not isinstance(artifact, dict):
            raise TypeError(
                "Artifact must be a dictionary"
            )

        return json.loads(
            json.dumps(artifact, allow_nan=False)
        )

    def _transition(self, target, artifact):

        if self.is_terminal:
            raise ExecutionStateError(
                "Execution is already terminated"
            )

        snapshot = self._snapshot(artifact)

        previous = self.stage
        elapsed = perf_counter() - self._started

        self._artifacts[target.value] = snapshot
        self._stage = target

        self._history.append({
            "from": previous.value,
            "to": target.value,
            "elapsed_seconds": elapsed
        })

        if target in TERMINAL_STATES:
            self._finished = elapsed

    # ----------------------------------------------
    # 5. Controlled state advancement
    # ----------------------------------------------

    def advance(self, target, artifact):

        if not isinstance(target, ExecutionStage):
            raise TypeError(
                "Target must be an ExecutionStage"
            )

        if self.is_terminal:
            raise ExecutionStateError(
                "Execution is already terminated"
            )

        expected = TRANSITIONS.get(self.stage)

        if target != expected:
            raise ExecutionStateError(
                f"Invalid transition: "
                f"{self.stage.value} -> {target.value}"
            )

        # These stages require future trusted
        # validation and execution components.
        # Caller-supplied flags cannot authorize them.

        protected_states = {
            ExecutionStage.PREFLIGHT_PASSED,
            ExecutionStage.AUTHORIZED,
            ExecutionStage.RENDERING,
            ExecutionStage.OUTPUT_VALIDATED,
            ExecutionStage.COMPLETED
        }

        if target in protected_states:
            raise ExecutionStateError(
                f"{target.value} is disabled "
                "until execution integration"
            )

        snapshot = self._snapshot(artifact)

        if target == ExecutionStage.PLAN_LOADED:

            if (
                snapshot.get("instruction")
                != self.instruction
            ):
                raise ExecutionStateError(
                    "Plan instruction mismatch"
                )

            if (
                snapshot.get(
                    "production_execution_authorized"
                ) is not False
            ):
                raise ExecutionStateError(
                    "Invalid planning authorization flag"
                )

            if (
                snapshot.get("rendering_verified")
                is not False
            ):
                raise ExecutionStateError(
                    "Unexpected rendering claim"
                )

        self._transition(target, snapshot)

    # ----------------------------------------------
    # 6. Failure and cancellation
    # ----------------------------------------------

    def fail(self, reason):

        self._terminate(
            ExecutionStage.FAILED,
            reason
        )

    def cancel(self, reason):

        self._terminate(
            ExecutionStage.CANCELLED,
            reason
        )

    def _terminate(self, target, reason):

        if (
            not isinstance(reason, str)
            or not reason.strip()
        ):
            raise ValueError(
                "Termination reason is required"
            )

        self._transition(target, {
            "reason": reason,
            "previous_stage": self.stage.value
        })

    # ----------------------------------------------
    # 7. Execution report
    # ----------------------------------------------

    def to_dict(self):

        elapsed = (
            self._finished
            if self._finished is not None
            else perf_counter() - self._started
        )

        return {
            "schema_version": "1.0",
            "phase": "118.1",
            "execution_id": self.execution_id,
            "instruction": self.instruction,
            "stage": self.stage.value,
            "is_terminal": self.is_terminal,
            "artifacts": self.artifacts,
            "history": self.history,
            "processing_seconds": elapsed,
            "production_execution_authorized": False,
            "rendering_verified": False
        }


# --------------------------------------------------
# 8. Unit tests
# --------------------------------------------------

class TestExecutionState(unittest.TestCase):

    def setUp(self):

        self.instruction = "Keep the main person visible"

        self.state = ExecutionState(
            self.instruction
        )

        self.plan = {
            "instruction": self.instruction,
            "production_execution_authorized": False,
            "rendering_verified": False
        }

    def load_plan(self):

        self.state.advance(
            ExecutionStage.PLAN_LOADED,
            self.plan
        )

    def test_initialization(self):

        self.assertEqual(
            self.state.stage,
            ExecutionStage.INITIALIZED
        )

    def test_plan_loading(self):

        self.load_plan()

        self.assertEqual(
            self.state.stage,
            ExecutionStage.PLAN_LOADED
        )

    def test_invalid_instruction(self):

        with self.assertRaises(ValueError):
            ExecutionState(" ")

    def test_stage_skipping(self):

        with self.assertRaises(ExecutionStateError):

            self.state.advance(
                ExecutionStage.RENDERING,
                {}
            )

    def test_preflight_disabled(self):

        self.load_plan()

        with self.assertRaises(ExecutionStateError):

            self.state.advance(
                ExecutionStage.PREFLIGHT_PASSED,
                {"passed": True}
            )

    def test_unsafe_plan(self):

        self.plan[
            "production_execution_authorized"
        ] = True

        with self.assertRaises(ExecutionStateError):
            self.load_plan()

    def test_instruction_mismatch(self):

        self.plan["instruction"] = "Different request"

        with self.assertRaises(ExecutionStateError):
            self.load_plan()

    def test_failure(self):

        self.load_plan()
        self.state.fail("Missing execution evidence")

        self.assertEqual(
            self.state.stage,
            ExecutionStage.FAILED
        )

        self.assertTrue(self.state.is_terminal)

    def test_cancellation(self):

        self.state.cancel("Cancelled by user")

        self.assertEqual(
            self.state.stage,
            ExecutionStage.CANCELLED
        )

    def test_terminal_state_protection(self):

        self.state.fail("Test failure")

        with self.assertRaises(ExecutionStateError):
            self.load_plan()

    def test_artifact_isolation(self):

        self.load_plan()

        self.plan["instruction"] = "Modified"

        stored = self.state.artifacts["plan_loaded"]

        self.assertEqual(
            stored["instruction"],
            self.instruction
        )

        stored["instruction"] = "Another modification"

        self.assertEqual(
            self.state.artifacts[
                "plan_loaded"
            ]["instruction"],
            self.instruction
        )

    def test_history(self):

        self.load_plan()
        self.state.fail("Test failure")

        self.assertEqual(
            len(self.state.history),
            3
        )

    def test_serialization(self):

        self.load_plan()

        report = self.state.to_dict()

        json.dumps(report, allow_nan=False)

        self.assertFalse(
            report["production_execution_authorized"]
        )

        self.assertFalse(
            report["rendering_verified"]
        )

    def test_invalid_artifact(self):

        self.plan["invalid"] = float("nan")

        with self.assertRaises(ValueError):
            self.load_plan()

        self.assertEqual(
            self.state.stage,
            ExecutionStage.INITIALIZED
        )

    def test_unique_execution_ids(self):

        another = ExecutionState(
            self.instruction
        )

        self.assertNotEqual(
            self.state.execution_id,
            another.execution_id
        )

    def test_repeated_termination(self):

        self.state.cancel("User cancelled")

        with self.assertRaises(ExecutionStateError):
            self.state.fail("Another failure")


if __name__ == "__main__":

    unittest.main(verbosity=2)