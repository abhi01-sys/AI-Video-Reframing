"""Phase 117.2: offline audit of a multi-scene planning report."""
import argparse
import json
import math
from collections import Counter
from copy import deepcopy
from pathlib import Path


def validate_video(report, metadata, expected_ratio):
    checks = []
    def check(name, condition, scene_id=None):
        checks.append(dict(check=name, passed=bool(condition), scene_id=scene_id))
    source = metadata['video_info']
    total = source['total_frames']
    expected = sorted(metadata['scenes'], key=lambda s: s['start_frame'])
    rows = report['scenes']
    check('valid_target_ratio', expected_ratio in ('9:16','16:9','1:1','4:5'))
    check('source_timeline', bool(expected) and expected[0]['start_frame']==0 and expected[-1]['end_frame']==total and all(s['end_frame']>s['start_frame'] for s in expected) and all(a['end_frame']==b['start_frame'] for a,b in zip(expected,expected[1:])))
    check('unique_source_ids', len({s['scene_id'] for s in expected})==len(expected))
    keys = ('scene_id','start_frame','end_frame')
    check('exact_scene_timeline', [tuple(s[k] for k in keys) for s in rows]==[tuple(s[k] for k in keys) for s in expected])
    check('source_totals', report['total_frames']==total and report['total_scenes']==len(expected))
    check('video_safety', report.get('production_execution_authorized') is False and report.get('rendering_verified') is False)
    counts = Counter(s['stage'] for s in rows)
    planned_frames = 0
    baseline = None
    for row in rows:
        sid = row['scene_id']
        result = row.get('result') or {}
        a = result.get('artifacts', {})
        stage = row['stage']
        check('terminal_status', stage in ('planned','abstained','blocked'), sid)
        check('result_identity', result.get('scene_id')==sid and result.get('stage')==stage and result.get('instruction')==report['instruction'],sid)
        check('scene_safety', result.get('production_execution_authorized') is False and result.get('rendering_verified') is False,sid)
        intent = a.get('intent')
        if baseline is None and isinstance(intent,dict): baseline = intent
        check('global_intent', isinstance(intent,dict) and intent==baseline and intent.get('original_instruction')==report['instruction'] and intent.get('aspect_ratio')==expected_ratio,sid)
        check('scene_gate', a.get('decision',{}).get('planning_gate_passed') is (stage=='planned'),sid)
        if stage!='planned': continue
        planned_frames += row['end_frame']-row['start_frame']
        recovery = a.get('recovery',{})
        plan = recovery.get('plan',{})
        trajectory = recovery.get('trajectory',{})
        ids = plan.get('selected_objects',[])
        check('recovery_gate', recovery.get('status') in ('preserved','repaired','fallback_selected') and recovery.get('geometry_recovery_verified') is True and recovery.get('execution_authorized') is False and recovery.get('rendering_verified') is False,sid)
        validation = recovery.get('final_validation') or {}
        stages = validation.get('stage_results',[])
        check('final_validation_gates', [(s.get('stage'),s.get('status')) for s in stages]==[('structural','passed'),('semantic','passed'),('geometry','passed'),('execution','failed')] and validation.get('scene_id')==sid and validation.get('execution_authorized') is False and validation.get('rendering_verified') is False,sid)
        check('plan_identity', plan.get('scene_id')==trajectory.get('scene_id')==sid and bool(ids) and len(set(ids))==len(ids) and Counter(ids)==Counter(trajectory.get('selected_objects',[]))==Counter(a.get('subject_selection',{}).get('selected_objects',[])),sid)
        check('output_format', plan.get('aspect_ratio')==trajectory.get('aspect_ratio')==expected_ratio and plan.get('layout')==trajectory.get('planning_mode'),sid)
        check('source_geometry', trajectory.get('source_width')==source['width'] and trajectory.get('source_height')==source['height'] and trajectory.get('fps')==source['fps'],sid)
        frames = trajectory.get('frames',[])
        check('frame_sequence', [f.get('frame_id') for f in frames]==list(range(row['start_frame'],row['end_frame'])) and trajectory.get('total_scene_frames')==len(frames),sid)
        check('frame_assignments', bool(frames) and all(f.get('layout')==plan.get('layout') and Counter(x for v in f.get('viewports',[]) for x in v.get('object_ids',[]))==Counter(ids) for f in frames),sid)
        check('trajectory_safety', trajectory.get('execution_verified') is False,sid)
    expected_counts = {k:counts[k] for k in ('planned','abstained','blocked')}
    check('summary_counts', report.get('status_counts')==expected_counts)
    check('summary_coverage', report.get('planned_frames')==planned_frames and math.isclose(report.get('planned_frame_percent',-1),100*planned_frames/total,abs_tol=1e-6))
    complete = bool(rows) and counts['planned']==len(expected)==len(rows)
    check('summary_scene_gate', report.get('all_scene_gates_passed') is complete)
    passed = all(c['passed'] for c in checks)
    return dict(phase='117.2', expected_aspect_ratio=expected_ratio, checks=checks, total_checks=len(checks), passed_checks=sum(c['passed'] for c in checks), failed_checks=[c for c in checks if not c['passed']], global_consistency_verified=passed, all_scenes_planned=complete, video_planning_gate_passed=passed and complete, planned_frames=planned_frames, total_frames=total, production_execution_authorized=False, rendering_verified=False, physical_identity_verified=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',default='output/multi_scene_planning_result.json')
    p.add_argument('--metadata',default='output/semantic_metadata/unified_scene_metadata.json')
    p.add_argument('--ratio',required=True,choices=['9:16','16:9','1:1','4:5'])
    p.add_argument('--output',default='output/global_consistency_result.json')
    args=p.parse_args()
    try:
        result=validate_video(json.loads(Path(args.report).read_text(encoding='utf-8')),json.loads(Path(args.metadata).read_text(encoding='utf-8')),args.ratio)
    except (KeyError,TypeError,ValueError,AttributeError,ZeroDivisionError,OSError) as exc:
        result=dict(phase='117.2',error=f'{type(exc).__name__}: {exc}',global_consistency_verified=False,video_planning_gate_passed=False,production_execution_authorized=False,rendering_verified=False)
    path=Path(args.output); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print({k:v for k,v in result.items() if k!='checks'})

if __name__=='__main__': main()
