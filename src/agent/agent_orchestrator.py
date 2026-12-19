"""Chapter 115: scene orchestration with injected layout/trajectory adapters.
No rendering or model initialization is performed by this module.
"""
from dataclasses import asdict
from copy import deepcopy
import unittest
from types import SimpleNamespace
from .agent_state import AgentState, Stage


class PlanningAbstention(Exception):
    """Expected infeasibility, not an internal error."""


class AgentOrchestrator:
    def __init__(self, intent_parser, evidence_pipeline, reasoner,
                 layout_adapter, trajectory_adapter, recovery):
        self.parser = intent_parser
        self.evidence = evidence_pipeline
        self.reasoner = reasoner
        self.layout = layout_adapter
        self.trajectory = trajectory_adapter
        self.recovery = recovery

    def plan_scene(self, instruction, scene_id):
        state = AgentState(instruction, scene_id)
        try:
            intent, response = self.parser.parse(instruction)
            state.advance(Stage.INTENT, asdict(intent))
            # Enforce intent restrictions before any scene-level work.
            if intent.ambiguities:
                state.finish(Stage.ABSTAINED, 'Ambiguous instruction: clarification required')
                return state.to_dict()
            if intent.unsupported_requests:
                state.finish(Stage.ABSTAINED, 'Unsupported instruction requirements')
                return state.to_dict()
            evidence = self.evidence.build(scene_id, intent)
            if evidence['context']['scene_id'] != scene_id:
                raise ValueError('Evidence scene mismatch')
            state.advance(Stage.EVIDENCE, evidence)
            decision = self.reasoner.reason(evidence['context'], evidence['ranking'],
                                            evidence['selection'], evidence['semantic'])
            state.advance(Stage.SUBJECT_SELECTION, decision)
            if decision.get('accepted') is not True:
                state.finish(Stage.BLOCKED, 'Subject reasoning not accepted')
                return state.to_dict()
            if decision.get('decision_status') != 'selected':
                state.finish(Stage.ABSTAINED, 'Subject selection did not produce a tracking target')
                return state.to_dict()
            ids = decision['selected_objects']
            if not ids or len(set(ids)) != len(ids):
                raise ValueError('Invalid subject selection')
            # Adapter contracts are deliberately separate from existing module APIs.
            plan = self.layout(scene_id, intent, deepcopy(evidence), deepcopy(decision))
            if plan['scene_id'] != scene_id or sorted(plan['selected_objects']) != sorted(ids):
                raise ValueError('Layout identity mismatch')
            state.advance(Stage.LAYOUT, plan)
            trajectory, context = self.trajectory(deepcopy(plan), intent, deepcopy(evidence))
            if trajectory['scene_id'] != scene_id or sorted(trajectory['selected_objects']) != sorted(ids):
                raise ValueError('Trajectory identity mismatch')
            state.advance(Stage.TRAJECTORY, trajectory)
            result = self.recovery.recover(deepcopy(plan), deepcopy(trajectory), deepcopy(context))
            state.advance(Stage.RECOVERY, result)
            if result.get('execution_authorized') is not False or result.get('rendering_verified') is not False:
                raise ValueError('Unexpected execution or rendering claim')
            status = result.get('status')
            if status in {'preserved', 'repaired', 'fallback_selected'}:
                final = result.get('final_validation') or {}
                stages = {s['stage']: s['status'] for s in final.get('stage_results', [])}
                if result.get('geometry_recovery_verified') is not True or not all(stages.get(s) == 'passed' for s in ('structural','semantic','geometry')) or stages.get('execution') != 'failed':
                    raise ValueError('Final validation gate failed')
                for artifact in (result['plan'], result['trajectory']):
                    if artifact['scene_id'] != scene_id or sorted(artifact['selected_objects']) != sorted(ids):
                        raise ValueError('Recovery identity mismatch')
                state.finish(Stage.PLANNED, 'Recovery gates passed; rendering disabled', planning_gate_passed=True)
            elif status == 'abstained':
                state.finish(Stage.ABSTAINED, 'Recovery abstained')
            else:
                state.finish(Stage.BLOCKED, 'Recovery blocked or unknown status')
        except PlanningAbstention as exc:
            state.finish(Stage.ABSTAINED, str(exc))
        except Exception as exc:
            state.finish(Stage.BLOCKED, f'{type(exc).__name__}: {exc}')
        return state.to_dict()


class OrchestratorTests(unittest.TestCase):
    def setUp(self):
        from .intent_schema import UserIntent
        intent = self.intent = UserIntent(original_instruction='Keep person')
        self.plan = dict(scene_id=1, selected_objects=['S1_ID1'])
        self.result = dict(status='preserved', plan=self.plan, trajectory=self.plan,
                           execution_authorized=False, rendering_verified=False,
                           geometry_recovery_verified=True, final_validation={'stage_results':[
                               dict(stage=s,status='passed') for s in ('structural','semantic','geometry')]+[dict(stage='execution',status='failed')]})
        self.agent = AgentOrchestrator(SimpleNamespace(parse=lambda x:(intent,None)),
            SimpleNamespace(build=lambda s,i:dict(context={'scene_id':s},ranking={},selection={},semantic={})),
            SimpleNamespace(reason=lambda *a:dict(scene_id=1,accepted=True,decision_status='selected',selected_objects=['S1_ID1'])),
            lambda *a:deepcopy(self.plan), lambda *a:(deepcopy(self.plan),{}),
            SimpleNamespace(recover=lambda *a:deepcopy(self.result)))
    def run_scene(self): return self.agent.plan_scene('Keep person',1)
    def test_ambiguity_gate(self):
        self.intent.ambiguities = ['Improvement unspecified']
        self.assert_early_abstention('Ambiguous instruction: clarification required')

    def test_unsupported_gate(self):
        self.intent.unsupported_requests = ['Unsupported operation']
        self.assert_early_abstention('Unsupported instruction requirements')

    def assert_early_abstention(self, reason):
        from unittest.mock import Mock
        self.agent.evidence.build = Mock(side_effect=AssertionError('Evidence must not run'))
        self.agent.reasoner.reason = Mock()
        self.agent.layout = Mock()
        self.agent.trajectory = Mock()
        self.agent.recovery.recover = Mock()
        result = self.run_scene()
        self.assertEqual(result['stage'], 'abstained')
        self.assertEqual(result['artifacts']['decision']['reason'], reason)
        self.assertEqual(set(result['artifacts']), {'intent', 'decision'})
        self.assertFalse(result['artifacts']['decision']['planning_gate_passed'])
        self.assertFalse(result['production_execution_authorized'])
        self.assertFalse(result['rendering_verified'])
        for operation in (self.agent.evidence.build, self.agent.reasoner.reason,
                          self.agent.layout, self.agent.trajectory, self.agent.recovery.recover):
            operation.assert_not_called()

    def test_success(self): self.assertEqual(self.run_scene()['stage'],'planned')
    def test_bad_gate(self):
        self.result['geometry_recovery_verified']=False
        self.assertEqual(self.run_scene()['stage'],'blocked')
    def test_execution_claim(self):
        self.result['execution_authorized']=True
        self.assertEqual(self.run_scene()['stage'],'blocked')
    def test_abstention(self):
        self.result['status']='abstained'
        self.assertEqual(self.run_scene()['stage'],'abstained')
    def test_identity(self):
        self.agent.layout=lambda *a:dict(scene_id=2,selected_objects=['S1_ID1'])
        self.assertEqual(self.run_scene()['stage'],'blocked')
    def test_exception(self):
        def fail(*a): raise RuntimeError('simulated')
        self.agent.trajectory=fail
        self.assertEqual(self.run_scene()['stage'],'blocked')
    def test_no_target(self):
        self.agent.reasoner.reason=lambda *a:dict(accepted=True,decision_status='target_not_found')
        self.assertEqual(self.run_scene()['stage'],'abstained')
    def test_no_authorization(self):
        self.assertIs(self.run_scene()['production_execution_authorized'],False)

if __name__ == '__main__':
    unittest.main(verbosity=2)
