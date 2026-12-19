"""Chapter 113.1: conservative repair-first recovery; never authorizes rendering."""
from copy import deepcopy
from collections import Counter
from .validation_controller import ValidationController, ValidationContext, ValidationStage
from .structural_plan_validator import StructuralPlanValidator
from .semantic_plan_validator import SemanticPlanValidator
from .geometry_execution_validator import GeometryPlanValidator, ExecutionFeasibilityValidator
from .error_classifier import RecoveryDecisionEngine
from .automatic_plan_repair import AutomaticPlanRepairEngine, trajectory_signature
from .intelligent_fallback_planner import IntelligentFallbackPlanner, verify_identity, evaluate_coverage, get_fallback_modes

RECOVERABLE_GEOMETRY = {
    'CROP_OUT_OF_BOUNDS', 'NON_INTEGER_CROP', 'SUBJECT_CONTAINMENT_FAILURE',
    'CROP_DIMENSION_MISMATCH', 'CAMERA_CENTER_MISMATCH', 'CROP_ASPECT_RATIO_MISMATCH',
}

class RecoveryOrchestrator:
    def __init__(self):
        self.controller = ValidationController()
        for stage, validator in (
            (ValidationStage.STRUCTURAL, StructuralPlanValidator()),
            (ValidationStage.SEMANTIC, SemanticPlanValidator()),
            (ValidationStage.GEOMETRY, GeometryPlanValidator()),
            (ValidationStage.EXECUTION, ExecutionFeasibilityValidator()),
        ):
            self.controller.register_validator(stage, validator)
        self.classifier = RecoveryDecisionEngine()
        self.repair_engine = AutomaticPlanRepairEngine()
        self.fallback_engine = None  # Lazy initialization avoids unnecessary metadata loading.

    def recover(self, plan, trajectory, context):
        original_plan, original = deepcopy(plan), deepcopy(trajectory)
        result = dict(status='blocked', plan=deepcopy(original_plan), trajectory=deepcopy(original),
                      initial_validation=None, final_validation=None, recovery_decision=None,
                      repair=None, fallback=None, geometry_recovery_verified=False,
                      execution_authorized=False, rendering_verified=False, reason=None)

        def finish(status, reason):
            result.update(status=status, reason=reason)
            return result

        def validate(p, t):
            ctx = deepcopy(context)
            ctx.scene_metadata['trajectory'] = deepcopy(t)
            # Existing execution validator reads capabilities from scene_metadata.
            # Do not accept stale capability declarations in this geometry-only chapter.
            ctx.renderer_capabilities = {}
            ctx.scene_metadata['renderer_capabilities'] = {}
            return self.controller.validate(p, ctx)

        def geometry_passed(report):
            return all(any(s['stage'] == stage and s['status'] == 'passed'
                           for s in report['stage_results'])
                       for stage in ('structural', 'semantic', 'geometry'))

        def complete(t):
            q = evaluate_coverage(t)
            return q['total_frames'] > 0 and q['missing_frames'] == 0 and q['coverage_percent'] == 100

        def accept(p, t, status):
            final = validate(p, t)
            result['final_validation'] = final
            if not (geometry_passed(final) and complete(t) and verify_identity(original, t)):
                return finish('blocked', 'Final revalidation or identity/coverage check failed')
            result.update(plan=deepcopy(p), trajectory=deepcopy(t), geometry_recovery_verified=True)
            return finish(status, 'Geometry and semantic gates passed; execution remains disabled')

        try:
            if not isinstance(context, ValidationContext):
                return finish('blocked', 'Invalid validation context')
            before = validate(original_plan, original)
            result['initial_validation'] = before
            if geometry_passed(before):
                if not complete(original):
                    return finish('abstained', 'Incomplete frame coverage')
                return accept(original_plan, original, 'preserved')
            issues = before['errors']
            decision = self.classifier.decide(issues)
            result['recovery_decision'] = decision
            if before['blocked_by'] != 'geometry' or not issues:
                return finish('blocked', 'Failure outside recoverable geometry stage')
            if decision.get('unknown_errors') != 0:
                return finish('blocked', 'Unknown or malformed recovery classification')
            if not {i['code'] for i in issues}.issubset(RECOVERABLE_GEOMETRY):
                return finish('blocked', 'Non-permitted geometry error')
            if not complete(original):
                return finish('abstained', 'Incomplete frame coverage')
            scene = context.scene_metadata['scene']
            video = context.scene_metadata['video_info']
            intent = context.user_intent
            if intent['camera_preference'] != 'auto':
                return finish('blocked', 'Explicit camera motion requires separate verification')
            repair = self.repair_engine.repair(deepcopy(original), deepcopy(scene), deepcopy(video))
            result['repair'] = repair
            if repair['repair_successful']:
                candidate = repair['trajectory']
                if trajectory_signature(original) != trajectory_signature(candidate):
                    return finish('blocked', 'Repair changed trajectory invariants')
                return accept(original_plan, candidate, 'repaired')
            # Only genuine infeasibility triggers fallback; exceptions and invariant failures stop.
            if repair['repair_status'] != 'repair_infeasible':
                return finish('blocked', 'Repair did not establish geometric infeasibility')
            if repair['trajectory'] != original or not repair['rollback_performed']:
                return finish('blocked', 'Repair rollback was not verified')
            policy = dict(requested_layout=intent['layout_preference'],
                          preserve_context=intent['preserve_context'],
                          background_effect=intent['background_effect'],
                          camera_preference=intent['camera_preference'])
            allowed = get_fallback_modes(original_mode=original['planning_mode'],
                                         selected_objects=original['selected_objects'], **policy)
            if not allowed:
                return finish('blocked', 'No permitted fallback layout')
            if self.fallback_engine is None:
                self.fallback_engine = IntelligentFallbackPlanner()
            fallback = self.fallback_engine.plan_fallback(deepcopy(original), deepcopy(scene), deepcopy(video), **policy)
            result['fallback'] = fallback
            if not fallback['fallback_successful']:
                return finish('abstained', 'No feasible fallback')
            mode = fallback['selected_fallback']
            candidate = fallback['trajectory']
            if mode not in allowed or candidate['planning_mode'] != mode or any(f['layout'] != mode for f in candidate['frames']):
                return finish('blocked', 'Fallback layout violates policy')
            updated = deepcopy(original_plan)
            updated.update(layout=mode, status='fallback', reason='Geometry recovery using permitted alternative layout.')
            if mode == 'fit_with_blur':
                updated.update(camera_strategy='static', camera_motion='static', background_effect='blur')
            else:
                updated.update(camera_strategy='group_tracking', camera_motion='smooth')
            return accept(updated, candidate, 'fallback_selected')
        except Exception as exc:
            return finish('blocked', f'{type(exc).__name__}: {exc}')

if __name__ == '__main__':
    engine = RecoveryOrchestrator()
    print('Recovery orchestrator initialized successfully.')
    print('Registered stages:', engine.controller.get_registered_stages())
    print('Production execution authorized: False')
