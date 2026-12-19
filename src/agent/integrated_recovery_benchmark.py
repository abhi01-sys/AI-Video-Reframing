"""Chapter 113.2: integration tests using Chapter 112.4's verified fixtures."""
import json
import tempfile
import time
from copy import deepcopy
from pathlib import Path
from collections import Counter

from .recovery_orchestrator import RecoveryOrchestrator
from .multi_subject_fallback_benchmark import (
    build_fixture, create_fixture_planner, build_infeasible_plan,
    inject_fault, SUBJECTS, RATIOS,
)
from .validation_controller import ValidationContext, ValidationStatus
from .geometry_execution_validator import GeometryPlanValidator
from .intelligent_fallback_planner import verify_identity, evaluate_coverage

REPORT = Path('output/integrated_recovery_benchmark.json')


def make_inputs(metadata, trajectory, effect='none', layout='auto', camera='auto'):
    mode = trajectory['planning_mode']
    plan = dict(scene_id=trajectory['scene_id'], layout=mode,
                selected_objects=list(trajectory['selected_objects']),
                camera_strategy='group_tracking', camera_motion='smooth',
                background_effect=effect, aspect_ratio=trajectory['aspect_ratio'],
                status='planned', reason='Controlled integration test.', warnings=[])
    if mode == 'fit_with_blur':
        plan.update(camera_strategy='static', camera_motion='static', background_effect='blur')
    intent = dict(target_category='person', subject_mode='multiple', subject_count=2,
                  layout_preference=layout, camera_preference=camera,
                  background_effect=effect, aspect_ratio=trajectory['aspect_ratio'],
                  preserve_context=False, unsupported_requests=[])
    context = ValidationContext(user_intent=intent, scene_metadata={
        'scene': deepcopy(metadata['scenes'][0]), 'video_info': deepcopy(metadata['video_info']),
        'fps': metadata['video_info']['fps'], 'attribute_verified': False})
    return plan, context


def run_case(engine, metadata, trajectory, name, expected, *, effect='none',
             layout='auto', camera='auto', plan_fault=None, expected_mode=None,
             expected_repair=None, fallback_expected=False, initial_stage=None):
    plan, context = make_inputs(metadata, trajectory, effect, layout, camera)
    if plan_fault == 'unknown_subject':
        plan['selected_objects'][0] = 'UNKNOWN_SUBJECT'
    elif plan_fault == 'missing_field':
        del plan['reason']
    original = deepcopy((plan, trajectory, context))
    result = engine.recover(plan, trajectory, context)
    accepted = expected in {'preserved', 'repaired', 'fallback_selected'}
    repair = result.get('repair') or {}
    fallback = result.get('fallback')
    initial = result.get('initial_validation') or {}
    checks = {
        'expected_status': result['status'] == expected,
        'input_immutable': (plan, trajectory, context) == original,
        'execution_disabled': result['execution_authorized'] is False,
        'rendering_unverified': result['rendering_verified'] is False,
        'acceptance_matches_expectation': result['geometry_recovery_verified'] is accepted,
        'fallback_call_matches_expectation': (fallback is not None) == fallback_expected,
        'repair_status_matches': repair.get('repair_status') == expected_repair,
    }
    if initial_stage is not None:
        checks['initial_failure_stage'] = initial.get('blocked_by') == initial_stage
    if accepted:
        final = result['trajectory']
        validation = GeometryPlanValidator().validate_trajectory(final, metadata['scenes'][0], metadata['video_info'])
        quality = evaluate_coverage(final)
        stages = {s['stage']: s['status'] for s in (result.get('final_validation') or {}).get('stage_results', [])}
        checks.update(independent_geometry=validation.status == ValidationStatus.PASSED,
                      identity_preserved=verify_identity(trajectory, final),
                      complete_coverage=quality['coverage_percent'] == 100 and quality['missing_frames'] == 0,
                      final_gates=all(stages.get(s) == 'passed' for s in ('structural','semantic','geometry')),
                      execution_gate_blocked=stages.get('execution') == 'failed',
                      plan_layout_consistent=all(f['layout'] == result['plan']['layout'] for f in final['frames']))
        if expected_mode is not None:
            checks['expected_layout'] = result['plan']['layout'] == expected_mode
        if expected == 'preserved':
            checks['unchanged_baseline'] = result['plan'] == plan and final == trajectory
    else:
        checks['rollback_or_preservation'] = result['plan'] == plan and result['trajectory'] == trajectory
    if fallback_expected:
        checks['repair_rollback_before_fallback'] = repair.get('rollback_performed') is True
    record = dict(name=name, expected=expected, actual=result['status'], reason=result['reason'],
                  initial_errors=[i['code'] for i in initial.get('errors', [])],
                  repair_status=repair.get('repair_status'), fallback_status=(fallback or {}).get('fallback_status'),
                  checks=checks, passed=all(checks.values()))
    print(('PASS' if record['passed'] else 'FAIL'), name, '->', result['status'])
    if not record['passed']:
        print('  ', result['reason'], [k for k,v in checks.items() if not v])
    return record


def main():
    start = time.perf_counter()
    results = []
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'metadata.json'
        for configuration, missing in [('close_subjects', False), ('separated_subjects', False), ('close_subjects', True)]:
            metadata = build_fixture(configuration, missing=missing)
            path.write_text(json.dumps(metadata), encoding='utf-8')
            planner = create_fixture_planner(path)
            engine = RecoveryOrchestrator()
            engine.fallback_engine = planner
            def test(trajectory, name, expected, **kwargs):
                results.append(run_case(engine, metadata, trajectory, name, expected, **kwargs))
            if missing:
                t = planner.generator.generate(1, SUBJECTS, '9:16', planning_mode='multi_subject')
                test(t, 'missing_observation', 'abstained')
            elif configuration == 'separated_subjects':
                t = build_infeasible_plan(planner, metadata, '9:16', 'multi_subject')
                test(t, 'infeasible_group_to_split', 'fallback_selected', expected_mode='split_screen',
                     expected_repair='repair_infeasible', fallback_expected=True, initial_stage='geometry')
                test(t, 'explicit_group_blocks_fallback', 'blocked', layout='multi_subject',
                     expected_repair='repair_infeasible', initial_stage='geometry')
            else:
                for ratio in RATIOS:
                    for mode in ('multi_subject', 'split_screen'):
                        t = planner.generator.generate(1, SUBJECTS, ratio, planning_mode=mode)
                        prefix = f'{ratio}_{mode}'
                        test(t, prefix+'_valid', 'preserved', expected_mode=mode, initial_stage='execution')
                        test(inject_fault(t,'negative_boundary'), prefix+'_repair', 'repaired',
                             expected_mode=mode, expected_repair='repaired', initial_stage='geometry')
                        for fault in ('unknown_subject','duplicate_subject'):
                            test(inject_fault(t,fault), prefix+'_'+fault, 'blocked', initial_stage='geometry')
                        test(t, prefix+'_invalid_plan', 'blocked', plan_fault='missing_field', initial_stage='structural')
                        test(t, prefix+'_unknown_plan_subject', 'blocked', plan_fault='unknown_subject', initial_stage='semantic')
                        test(inject_fault(t,'negative_boundary'), prefix+'_explicit_camera', 'blocked',
                             camera='group_tracking', initial_stage='geometry')
    summary = dict(total_experiments=len(results), passed_experiments=sum(r['passed'] for r in results),
                   failed_experiments=sum(not r['passed'] for r in results),
                   total_checks=sum(len(r['checks']) for r in results),
                   passed_checks=sum(sum(r['checks'].values()) for r in results),
                   actual_status_distribution=dict(Counter(r['actual'] for r in results)),
                   processing_seconds=time.perf_counter()-start,
                   production_execution_authorized=False, rendering_verified=False)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(dict(phase='9.8.8.2', summary=summary, experiments=results), indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print('Report:', REPORT)
    if summary['failed_experiments']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
