"""Phase 9.9: independent agent lifecycle state contract."""
from dataclasses import dataclass, field, asdict
from enum import Enum
from copy import deepcopy
from time import perf_counter
import json
import unittest


class Stage(str, Enum):
    INITIALIZED = 'initialized'
    INTENT = 'intent'
    EVIDENCE = 'evidence'
    SUBJECT_SELECTION = 'subject_selection'
    LAYOUT = 'layout'
    TRAJECTORY = 'trajectory'
    RECOVERY = 'recovery'
    PLANNED = 'planned'
    BLOCKED = 'blocked'
    ABSTAINED = 'abstained'


ORDER = list(Stage)[:8]
TERMINAL = {Stage.PLANNED, Stage.BLOCKED, Stage.ABSTAINED}


def snapshot(value):
    """Accept only serializable data and detach caller-owned objects."""
    return json.loads(json.dumps(value, allow_nan=False))


@dataclass
class AgentState:
    instruction: str
    scene_id: int
    stage: Stage = field(default=Stage.INITIALIZED, init=False)
    artifacts: dict = field(default_factory=dict, init=False)
    history: list = field(default_factory=list, init=False)
    _started: float = field(default_factory=perf_counter, init=False, repr=False)

    def __post_init__(self):
        if not isinstance(self.instruction, str) or not self.instruction.strip():
            raise ValueError('Instruction must be nonempty')
        if type(self.scene_id) is not int or self.scene_id < 1:
            raise ValueError('Invalid scene ID')

    def advance(self, target, artifact):
        """Record a completed stage; no skipping or terminal reopening."""
        if not isinstance(target, Stage) or self.stage in TERMINAL:
            raise ValueError('Invalid transition')
        if target in (Stage.PLANNED, Stage.BLOCKED, Stage.ABSTAINED):
            raise ValueError('Use finish for terminal decisions')
        if ORDER.index(target) != ORDER.index(self.stage) + 1:
            raise ValueError('Stage order violation')
        if not isinstance(artifact, dict):
            raise ValueError('Artifact must be a dictionary')
        data = snapshot(artifact)
        if 'scene_id' in data and (type(data['scene_id']) is not int or data['scene_id'] != self.scene_id):
            raise ValueError('Scene identity mismatch')
        self.artifacts[target.value] = data
        self._transition(target)

    def _transition(self, target):
        self.history.append({'from': self.stage.value, 'to': target.value,
                             'elapsed_seconds': perf_counter() - self._started})
        self.stage = target

    def finish(self, target, reason, *, planning_gate_passed=False):
        if self.stage in TERMINAL or target not in TERMINAL or not isinstance(target, Stage):
            raise ValueError('Invalid terminal transition')
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError('Reason required')
        if target == Stage.PLANNED and (self.stage != Stage.RECOVERY or planning_gate_passed is not True):
            raise ValueError('Planning gate required')
        self.artifacts['decision'] = {'reason': reason, 'planning_gate_passed': target == Stage.PLANNED}
        self._transition(target)

    def to_dict(self):
        return snapshot({'schema_version': '1.0', 'instruction': self.instruction,
                         'scene_id': self.scene_id, 'stage': self.stage.value,
                         'artifacts': self.artifacts, 'history': self.history,
                         'production_execution_authorized': False,
                         'rendering_verified': False})


class StateTests(unittest.TestCase):
    def setUp(self):
        self.s = AgentState('Keep main person visible', 1)

    def test_happy_path(self):
        for stage in ORDER[1:-1]:
            self.s.advance(stage, {'scene_id': 1})
        self.s.finish(Stage.PLANNED, 'validated', planning_gate_passed=True)
        self.assertEqual(self.s.stage, Stage.PLANNED)
        self.assertFalse(self.s.to_dict()['production_execution_authorized'])

    def test_skip(self):
        with self.assertRaises(ValueError): self.s.advance(Stage.LAYOUT, {})

    def test_early_success(self):
        with self.assertRaises(ValueError): self.s.finish(Stage.PLANNED, 'invalid', planning_gate_passed=True)

    def test_identity(self):
        with self.assertRaises(ValueError): self.s.advance(Stage.INTENT, {'scene_id': 2})

    def test_snapshot(self):
        a = {'values': [1]}
        self.s.advance(Stage.INTENT, a)
        a['values'].append(2)
        b = self.s.to_dict(); b['artifacts']['intent']['values'].append(3)
        self.assertEqual(self.s.artifacts['intent']['values'], [1])

    def test_terminal(self):
        self.s.finish(Stage.BLOCKED, 'invalid evidence')
        with self.assertRaises(ValueError): self.s.advance(Stage.INTENT, {})

    def test_abstain(self):
        self.s.finish(Stage.ABSTAINED, 'missing evidence')
        self.assertEqual(self.s.stage, Stage.ABSTAINED)

    def test_gate(self):
        for stage in ORDER[1:-1]: self.s.advance(stage, {})
        with self.assertRaises(ValueError): self.s.finish(Stage.PLANNED, 'invalid')

    def test_invalid_inputs(self):
        for instruction, scene in [('', 1), ('x', True), ('x', 0)]:
            with self.assertRaises(ValueError): AgentState(instruction, scene)

    def test_nonfinite(self):
        with self.assertRaises(ValueError): self.s.advance(Stage.INTENT, {'x': float('nan')})
        self.assertEqual(self.s.stage, Stage.INITIALIZED)


if __name__ == '__main__':
    unittest.main(verbosity=2)
