"""Chapter 116: conservative tracking-layout adapters and local CLI."""
import argparse
import json
from dataclasses import asdict
from copy import deepcopy
from pathlib import Path
from .agent_orchestrator import AgentOrchestrator, PlanningAbstention
from .intelligent_fallback_planner import IntelligentFallbackPlanner, get_fallback_modes
from .geometry_execution_validator import GeometryPlanValidator
from .validation_controller import ValidationContext
from .camera_trajectory_generator import CameraTrajectoryGenerator
from .constrained_camera_smoother import ConstrainedCameraSmoother
from .recovery_orchestrator import RecoveryOrchestrator


def tracking_mode(ids):
    return 'single_subject' if len(ids) == 1 else 'multi_subject'


def check_raw(raw, plan, analyzer):
    if raw.get('passed') is not True:
        raise ValueError('Raw trajectory validation failed')
    if (raw['scene_id'] != plan['scene_id'] or
        sorted(raw['selected_objects']) != sorted(plan['selected_objects']) or
        raw['aspect_ratio'] != plan['aspect_ratio']):
        raise ValueError('Trajectory identity mismatch')
    result = GeometryPlanValidator().validate_trajectory(
        raw, analyzer.get_scene(plan['scene_id']), analyzer.video_info)
    if result.status.value != 'passed':
        raise ValueError('Independent geometry validation failed')
    if not raw['frames'] or any(
        f['layout'] == 'none' or any(f['subject_bboxes'].get(i) is None
        for i in plan['selected_objects']) for f in raw['frames']):
        raise PlanningAbstention('Incomplete subject geometry')


class LayoutAdapter:
    def __init__(self, generator):
        self.generator = generator

    def __call__(self, scene_id, intent, evidence, decision):
        ids = list(decision['selected_objects'])
        if evidence['context']['scene_id'] != scene_id or not ids or len(set(ids)) != len(ids):
            raise ValueError('Invalid scene or subject identity')
        requested = intent.layout_preference
        mode = tracking_mode(ids) if requested in ('auto', 'fit_with_blur') else requested
        if not ((mode == 'single_subject' and len(ids) == 1) or
                (mode == 'multi_subject' and len(ids) >= 2) or
                (mode == 'split_screen' and len(ids) == 2)):
            raise ValueError('Unsupported layout or subject count')
        camera = 'subject_tracking' if len(ids) == 1 else 'group_tracking'
        plan = dict(scene_id=scene_id, selected_objects=ids, layout=mode,
                    camera_strategy=camera, camera_motion='smooth',
                    background_effect='none', aspect_ratio=intent.aspect_ratio,
                    status='planned', reason='Feasibility-aware tracking layout.', warnings=[])
        raw = self.generator.generate(scene_id, ids, intent.aspect_ratio, mode)
        check_raw(raw, plan, self.generator.geometry_analyzer)
        layouts = {f['layout'] for f in raw['frames']}
        explicit_fit = requested == 'fit_with_blur'
        wants_context = intent.preserve_context
        allowed = get_fallback_modes(mode, ids, requested, wants_context,
                                     intent.background_effect, intent.camera_preference)
        if intent.background_effect == 'remove':
            raise PlanningAbstention('Background removal integration deferred')
        if explicit_fit or wants_context or layouts != {mode}:
            if (intent.background_effect == 'blur' and
                intent.camera_preference in ('auto', 'static') and
                (explicit_fit or (requested == 'auto' and wants_context) or
                 ('fit_with_blur' in allowed and layouts <= {mode, 'fit_with_blur'}))):
                plan.update(layout='fit_with_blur', camera_strategy='static',
                            camera_motion='static', background_effect='blur',
                            status='planned' if explicit_fit or wants_context else 'fallback',
                            reason='Permitted full-source layout selected after geometry preflight.')
                return plan
            raise PlanningAbstention('Requested crop or context layout infeasible; no permitted integrated alternative')
        if intent.background_effect != 'none':
            raise PlanningAbstention('Tracking-layout background effects integration deferred')
        if intent.camera_preference not in ('auto', 'smooth', camera):
            raise PlanningAbstention('Requested camera strategy not supported for tracking layout')
        return plan


class TrajectoryAdapter:
    def __init__(self, generator=None, smoother=None):
        self.generator = generator if generator is not None else CameraTrajectoryGenerator()
        self.smoother = smoother if smoother is not None else ConstrainedCameraSmoother()

    def __call__(self, plan, intent, evidence):
        sid = plan['scene_id']
        analyzer = self.generator.geometry_analyzer
        mode = tracking_mode(plan['selected_objects']) if plan['layout'] == 'fit_with_blur' else plan['layout']
        raw = self.generator.generate(sid, plan['selected_objects'], plan['aspect_ratio'], mode)
        check_raw(raw, plan, analyzer)
        if plan['layout'] == 'fit_with_blur':
            trajectory = IntelligentFallbackPlanner.build_full_source_candidate(raw)
        else:
            trajectory = self.smoother.smooth(raw, strategy='fixed_ema')
        check_raw(trajectory, plan, analyzer)
        if trajectory['planning_mode'] != plan['layout'] or any(f['layout'] != plan['layout'] for f in trajectory['frames']):
            raise ValueError('Plan and trajectory layout mismatch')
        context = ValidationContext(user_intent=asdict(intent), scene_metadata={
            'scene': deepcopy(analyzer.get_scene(sid)),
            'video_info': deepcopy(analyzer.video_info),
            'fps': analyzer.video_info['fps'], 'attribute_verified': False})
        return trajectory, context


def build_agent(provider):
    from .intent_parser import IntentParser
    from .hybrid_reasoning_benchmark import EvidencePipeline
    from .hybrid_reasoner import HybridReasoner
    generator = CameraTrajectoryGenerator()
    return AgentOrchestrator(IntentParser(provider), EvidencePipeline(), HybridReasoner(provider),
                             LayoutAdapter(generator), TrajectoryAdapter(generator), RecoveryOrchestrator())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=int, required=True)
    parser.add_argument('--instruction', required=True)
    args = parser.parse_args()
    from .ollama_provider import OllamaProvider
    agent = build_agent(OllamaProvider())
    result = agent.plan_scene(args.instruction, args.scene)
    path = Path('output/scene_pipeline_result.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print('Stage:', result['stage'])
    print('Decision:', result['artifacts'].get('decision'))
    print('Report:', path)
    print('Production execution authorized:', result['production_execution_authorized'])


if __name__ == '__main__':
    main()
