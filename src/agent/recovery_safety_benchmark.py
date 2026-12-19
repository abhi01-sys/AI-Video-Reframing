"""Chapter 113.3: real trajectory regression and adversarial recovery tests."""
import json
import time
import tempfile
from pathlib import Path
from copy import deepcopy
from collections import Counter
from unittest.mock import patch
from .integrated_recovery_benchmark import make_inputs
from .multi_subject_fallback_benchmark import build_fixture, create_fixture_planner, build_infeasible_plan, inject_fault, SUBJECTS
from .recovery_orchestrator import RecoveryOrchestrator
from .geometry_execution_validator import GeometryPlanValidator
from .validation_controller import ValidationStatus
from .intelligent_fallback_planner import evaluate_coverage, verify_identity

REPORT = Path('output/recovery_safety_benchmark.json')


def inputs(metadata, t):
    mode = t['planning_mode']
    effect = 'blur' if mode == 'fit_with_blur' else 'none'
    p, c = make_inputs(metadata, t, effect=effect)
    n = len(t['selected_objects'])
    c.user_intent.update(target_category='any', subject_count=n,
                         subject_mode='single' if n == 1 else 'multiple')
    if n == 1 and mode != 'fit_with_blur':
        p['camera_strategy'] = 'subject_tracking'
    return p, c


def test(engine, metadata, t, name, expected, category, *, final_failure=False, reason=None):
    p, c = inputs(metadata, t)
    original = deepcopy((p, t, c))
    r = engine.recover(p, t, c)
    accepted = expected in {'preserved', 'repaired', 'fallback_selected'}
    checks = dict(status=r['status'] == expected, immutable=(p,t,c) == original,
                  acceptance=r['geometry_recovery_verified'] is accepted,
                  execution_disabled=r['execution_authorized'] is False,
                  rendering_unverified=r['rendering_verified'] is False)
    if accepted:
        f = r['trajectory']
        q = evaluate_coverage(f)
        stages = {s['stage']:s['status'] for s in r['final_validation']['stage_results']}
        checks.update(identity=verify_identity(t,f), complete=q['coverage_percent']==100 and q['missing_frames']==0,
                      geometry=GeometryPlanValidator().validate_trajectory(f,metadata['scenes'][0],metadata['video_info']).status==ValidationStatus.PASSED,
                      gates=all(stages.get(s)=='passed' for s in ('structural','semantic','geometry')),
                      execution_gate=stages.get('execution')=='failed',
                      no_fallback=r['fallback'] is None)
        if expected=='preserved':
            checks['unchanged']=r['plan']==p and f==t
        if expected=='repaired':
            checks['repair_success']=r['repair']['repair_successful'] is True
    else:
        checks['rollback']=r['plan']==p and r['trajectory']==t
    if final_failure:
        checks['final_validation_rejected']=r['final_validation'] is not None and r['final_validation']['blocked_by']=='geometry'
    if reason:
        checks['reason']=reason in r['reason']
    record=dict(name=name,category=category,expected=expected,actual=r['status'],reason=r['reason'],checks=checks,passed=all(checks.values()))
    print('PASS' if record['passed'] else 'FAIL',name,r['status'],r['reason'])
    return record


def main():
    start=time.perf_counter()
    metadata=json.loads(Path('output/semantic_metadata/unified_scene_metadata.json').read_text(encoding='utf-8-sig'))
    bank=json.loads(Path('output/final_camera_trajectories.json').read_text(encoding='utf-8-sig'))['trajectories']
    scenes={s['scene_id']:s for s in metadata['scenes']}
    results=[]; excluded=[]; engine=RecoveryOrchestrator()
    for i,t in enumerate(bank):
        m=dict(video_info=metadata['video_info'],scenes=[scenes[t['scene_id']]])
        mode=t['planning_mode']; name=f'real_{i}_{t["scene_id"]}_{t["aspect_ratio"]}_{mode}'
        # Only uniform layout plans are supported by the current geometry gate.
        if not t['selected_objects'] or any(f['layout'] not in {mode,'none'} for f in t['frames']):
            excluded.append(dict(name=name,reason='Mixed layout or empty selection')); continue
        p,c=inputs(m,t)
        c.scene_metadata['trajectory']=deepcopy(t)
        pre=engine.controller.validate(p,c)
        stages={s['stage']:s['status'] for s in pre['stage_results']}
        if not all(stages.get(s)=='passed' for s in ('structural','semantic','geometry')):
            excluded.append(dict(name=name,reason='Baseline not eligible',blocked_by=pre['blocked_by'])); continue
        q=evaluate_coverage(t)
        complete=q['missing_frames']==0 and q['coverage_percent']==100
        results.append(test(engine,m,t,name,'preserved' if complete else 'abstained','real_baseline'))
        if complete and mode in {'single_subject','multi_subject','split_screen'}:
            results.append(test(engine,m,inject_fault(t,'negative_boundary'),name+'_repair','repaired','real_repair'))
            results.append(test(engine,m,inject_fault(t,'unknown_subject'),name+'_unknown','blocked','real_rejection'))
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'metadata.json'
        for config in ('close_subjects','separated_subjects'):
            m=build_fixture(config); path.write_text(json.dumps(m),encoding='utf-8')
            planner=create_fixture_planner(path); engine=RecoveryOrchestrator(); engine.fallback_engine=planner
            if config=='close_subjects':
                for ratio in ('9:16','16:9','1:1','4:5'):
                    t=planner.generator.generate(1,[SUBJECTS[0]],ratio,planning_mode='single_subject')
                    results.append(test(engine,m,t,ratio+'_single_valid','preserved','single_subject'))
                    bad=inject_fault(t,'negative_boundary')
                    results.append(test(engine,m,bad,ratio+'_single_repair','repaired','single_subject'))
                    original_repair=engine.repair_engine.repair
                    def corrupt(*args,**kwargs):
                        r=original_repair(*args,**kwargs)
                        if r['repair_successful']:
                            r['trajectory']=inject_fault(r['trajectory'],'negative_boundary')
                        return r
                    with patch.object(engine.repair_engine,'repair',side_effect=corrupt):
                        results.append(test(engine,m,bad,ratio+'_corrupt_repair','blocked','rollback',final_failure=True))
                    with patch.object(engine.repair_engine,'repair',side_effect=RuntimeError('injected repair exception')):
                        results.append(test(engine,m,bad,ratio+'_repair_exception','blocked','exception',reason='injected repair exception'))
            else:
                t=build_infeasible_plan(planner,m,'9:16','multi_subject')
                original_fallback=planner.plan_fallback
                def corrupt_fallback(*args,**kwargs):
                    r=original_fallback(*args,**kwargs)
                    if r['fallback_successful']:
                        r['trajectory']=inject_fault(r['trajectory'],'negative_boundary')
                    return r
                with patch.object(planner,'plan_fallback',side_effect=corrupt_fallback):
                    results.append(test(engine,m,t,'corrupt_fallback','blocked','rollback',final_failure=True))
                with patch.object(planner,'plan_fallback',side_effect=RuntimeError('injected fallback exception')):
                    results.append(test(engine,m,t,'fallback_exception','blocked','exception',reason='injected fallback exception'))
    counts=Counter(r['category'] for r in results)
    coverage_ok=all(counts[k]>0 for k in ('real_baseline','real_repair','real_rejection','single_subject','rollback','exception'))
    summary=dict(source_trajectories=len(bank),excluded_trajectories=len(excluded),total_experiments=len(results),passed_experiments=sum(r['passed'] for r in results),failed_experiments=sum(not r['passed'] for r in results),total_checks=sum(len(r['checks']) for r in results),passed_checks=sum(sum(r['checks'].values()) for r in results),category_counts=dict(counts),status_distribution=dict(Counter(r['actual'] for r in results)),required_categories_covered=coverage_ok,ready_for_final_report=coverage_ok and all(r['passed'] for r in results),processing_seconds=time.perf_counter()-start,production_execution_authorized=False,rendering_verified=False)
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    REPORT.write_text(json.dumps(dict(phase='9.8.8.3',summary=summary,excluded=excluded,experiments=results),indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2)); print('Report:',REPORT)
    if not summary['ready_for_final_report']: raise SystemExit(1)

if __name__=='__main__': main()
