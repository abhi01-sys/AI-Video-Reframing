"""119.3: fresh instruction planning and guarded diagnostic execution."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from .unified_agent_pipeline import fresh_plan, METADATA
from .global_consistency_validator import validate_video
from .full_video_execution import prepare, execute
from .source_video_verifier import fingerprint

CASES = [
 ('T1','Keep the main person visible in portrait format using a blurred background'),
 ('T2','Focus on the main person without background blur'),
 ('T3','Focus on the person holding a mobile phone'),
 ('T4','Focus on the person sitting on a bench'),
 ('T5','Keep two people visible together'),
 ('T6','Focus on an elephant'),
 ('T7','Remove the background'),
 ('T8','Make the video look better'),
]
SAFETY = dict(production_execution_authorized=False, rendering_verified=False, source_identity_verified=False)


def evaluate(source, metadata, directory, case, digest, planner=fresh_plan, renderer=execute):
    cid, instruction = case
    tick = perf_counter()
    result = dict(case_id=cid, instruction=instruction, **SAFETY)
    try:
        report = planner(metadata, instruction, '9:16')
        result['planning_seconds'] = perf_counter()-tick
        result['planning_report'] = report
        audit = validate_video(report, metadata, '9:16')
        result['global_validation'] = audit
        if report['instruction'] != instruction or not audit['global_consistency_verified']:
            raise ValueError('Planning consistency failed')
        result['status_counts'] = report['status_counts']
        result['planned_frame_percent'] = report['planned_frame_percent']
        result['intent_reuse'] = report.get('intent_reuse')
        result['scene_observations'] = [dict(scene_id=s['scene_id'], stage=s['stage'], intent=s['result']['artifacts'].get('intent'), decision=s['result']['artifacts'].get('decision'), selection=s['result']['artifacts'].get('subject_selection')) for s in report['scenes']]
        # Negative controls must never produce a rendered video in this experiment.
        if cid in ('T6','T7','T8'):
            result['stage'] = 'negative_control_review'
            result['negative_no_planned_scenes'] = report['status_counts']['planned']==0
        else:
            try:
                prepare(report, metadata, '9:16', 'fit_blur' if cid=='T1' else 'strict')
            except ValueError as exc:
                result.update(stage='preflight_rejected', reason=str(exc))
            else:
                evidence = renderer(source, report, metadata, directory/(cid+'.mp4'), '9:16', 'fit_blur' if cid=='T1' else 'strict', digest)
                result['execution'] = evidence
                if not evidence['diagnostic_execution_passed'] or any(evidence.get(k) is not False for k in SAFETY):
                    raise ValueError('Diagnostic execution evidence failed')
                result['stage'] = 'diagnostic_completed'
    except Exception as exc:
        result.update(stage='failed', error=f'{type(exc).__name__}: {exc}')
    result['source_preserved'] = fingerprint(source)==digest
    result['processing_seconds'] = perf_counter()-tick
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='input/test2.mp4')
    p.add_argument('--directory',default='output/instruction_integration_119_3')
    a=p.parse_args()
    source=Path(a.source).resolve(); directory=Path(a.directory).resolve()
    metadata=json.loads(METADATA.read_text(encoding='utf-8-sig'))
    digest=fingerprint(source)
    directory.mkdir(parents=True,exist_ok=False)
    rows=[]
    for case in CASES:
        row=evaluate(source,metadata,directory,case,digest)
        rows.append(row)
        (directory/(case[0]+'.json')).write_text(json.dumps(row,indent=2,allow_nan=False),encoding='utf-8')
        print(case[0],row['stage'],row.get('status_counts'),flush=True)
        if not row['source_preserved']:
            break
    summary=dict(phase='119.3', aspect_ratio='9:16', source_sha256=digest, experiments=len(rows), expected_experiments=len(CASES), diagnostic_completed=sum(r['stage']=='diagnostic_completed' for r in rows), preflight_rejected=sum(r['stage']=='preflight_rejected' for r in rows), failed=sum(r['stage']=='failed' for r in rows), negative_controls=[dict(case_id=r['case_id'],no_planned_scenes=r.get('negative_no_planned_scenes')) for r in rows if r['case_id'] in ('T6','T7','T8')], cases=[{k:v for k,v in r.items() if k not in ('planning_report','global_validation','scene_observations','execution')} for r in rows], **SAFETY)
    (directory/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    print(summary)

if __name__=='__main__':
    main()
