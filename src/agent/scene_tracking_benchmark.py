"""121.3.1: matched-frame diagnostic tracking benchmark; no production authority."""
import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

FLAGS = dict(production_execution_authorized=False, rendering_verified=False, source_identity_verified=False)
INSTRUCTION = 'Track the main person using a single subject crop in 9:16 format with smooth camera movement and no background effect'

def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def save(p, obj):
    Path(p).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')

def mean(values):
    return statistics.mean(values) if values else None

def compare(rows, baseline):
    index = {r['frame']-1:r for r in baseline}
    pairs = [(r,index[r['frame_id']]) for r in rows]
    common = [(r,b) for r,b in pairs if b['selected_bbox_visibility'] is not None and b['selected_detected']]
    steps = [(r,b) for r,b in pairs if r['crop_center_displacement_px'] is not None]
    return dict(matched_frames=len(pairs), common_visibility_frames=len(common),
        baseline_detection_rate_pct=100*sum(b['selected_detected'] for _,b in pairs)/len(pairs) if pairs else None,
        baseline_conditional_visibility_pct=mean([100*b['selected_bbox_visibility'] for _,b in common]),
        advanced_conditional_visibility_pct=mean([r['visibility_pct'] for r,_ in common]),
        advanced_all_eligible_visibility_pct=mean([r['visibility_pct'] for r,_ in pairs]),
        advanced_subject_area_pct=mean([r['subject_output_area_pct'] for r,_ in pairs]),
        matched_within_scene_steps=len(steps),
        baseline_center_displacement_px=mean([abs(b['crop_center_x']-index[r['frame_id']-1]['crop_center_x']) for r,b in steps]),
        advanced_center_displacement_px=mean([r['crop_center_displacement_px'] for r,_ in steps]),
        baseline_frame_processing_ms=mean([b['processing_ms'] for _,b in pairs]),
        advanced_render_only_ms=mean([r['render_ms'] for r,_ in pairs]),
        timing_scopes_equivalent=False, subject_identity_equivalence_verified=False)

def benchmark(a):
    from . import scene_video_writer as writer, runtime_capability_verifier as verifier
    from .execution_failure_recovery import run
    from .execution_preflight import preflight
    from .unified_agent_pipeline import fresh_plan
    from .source_video_verifier import fingerprint
    from .advanced_instrumented import measure_frame
    start=perf_counter(); metadata=load(a.metadata); baseline=load(a.baseline); bs=load(a.baseline_summary)
    digest=fingerprint(a.source); total=metadata['video_info']['total_frames']
    if bs['source_sha256']!=digest or bs['source_preserved'] is not True or bs['frames']!=total or [r['frame'] for r in baseline]!=list(range(1,total+1)):
        raise ValueError('Baseline source or frame sequence mismatch')
    tick=perf_counter(); report=fresh_plan(metadata,INSTRUCTION,'9:16'); planning=perf_counter()-tick
    save(a.directory/'planning_report.json',report)
    if report.get('instruction')!=INSTRUCTION: raise ValueError('Instruction mismatch')
    audit=preflight(report,metadata,'9:16',a.source); save(a.directory/'preflight.json',audit)
    checks=audit['checks']
    def passed(name,sid=None):
        hits=[c for c in checks if c['check']==name and c['scene_id']==sid]
        return len(hits)==1 and hits[0]['passed'] is True
    if not passed('source_file_available') or not passed('global_consistency') or any(c['check']=='preflight_input_or_validation_error' for c in checks):
        raise ValueError('Global diagnostic preflight failed')
    scenes=sorted(report['scenes'],key=lambda r:r['start_frame'])
    if [i for s in scenes for i in range(s['start_frame'],s['end_frame'])]!=list(range(total)) or len({s['scene_id'] for s in scenes})!=len(scenes):
        raise ValueError('Invalid scene coverage')
    rows=[]; outcomes=[]; original_render=writer.render_frame; original_write=verifier.write_scene
    ow,oh=writer.RESOLUTIONS['9:16']; execution_start=perf_counter()
    for s in scenes:
        sid=s['scene_id']; lo,hi=s['start_frame'],s['end_frame']; local=[]
        outcome=dict(scene_id=sid,start_frame=lo,end_frame=hi,frames=hi-lo,status='excluded',reason=s.get('reason'))
        outcomes.append(outcome)
        if not passed('scene_planned',sid) or not passed('geometry_replay',sid):
            outcome['reason']=outcome['reason'] or 'Scene preflight failed'; continue
        plan=s['result']['artifacts']['recovery']['plan']
        if (plan['layout'],plan['background_effect'],plan['aspect_ratio'])!=('single_subject','none','9:16'):
            outcome['reason']='Layout or effect mismatch'; continue
        def render(image,frame,plan,trajectory):
            tick=perf_counter(); out=original_render(image,frame,plan,trajectory); elapsed=perf_counter()-tick
            r=measure_frame(frame,plan,trajectory,ow,oh); x,y,right,bottom=r['viewport']; center=(x+right)/2
            if frame['frame_id']!=lo+len(local) or plan['scene_id']!=sid: raise ValueError('Frame order mismatch')
            r.update(frame_id=frame['frame_id'],scene_id=sid,render_ms=elapsed*1000,crop_center_x=center,
                crop_center_displacement_px=abs(center-local[-1]['crop_center_x']) if local else None)
            local.append(r); return out
        def write(*args,**kwargs):
            local.clear()  # each retry starts with an empty metric buffer
            return original_write(*args,**kwargs)
        tick=perf_counter()
        with patch.object(writer,'render_frame',render),patch.object(verifier,'write_scene',write):
            evidence=run(a.source,report,metadata,sid,'9:16')
        outcome.update(seconds=perf_counter()-tick,evidence=evidence)
        if evidence['diagnostic_execution_passed'] is not True or evidence['cleanup_verified'] is not True:
            outcome['reason']='Diagnostic execution or cleanup failed'; continue
        if [r['frame_id'] for r in local]!=list(range(lo,hi)):
            outcome['reason']='Metric frame coverage mismatch'; continue
        outcome.update(status='included',reason=None); rows.extend(local)
    execution=perf_counter()-execution_start
    save(a.directory/'scene_execution.json',outcomes); save(a.directory/'frame_metrics.json',rows)
    comparison=compare(rows,baseline); save(a.directory/'matched_comparison.json',comparison)
    preserved=fingerprint(a.source)==digest
    return dict(phase='121.3.1.1',benchmark_passed=bool(rows) and preserved,source_sha256=digest,source_preserved=preserved,
        total_frames=total,included_frames=len(rows),excluded_frames=total-len(rows),coverage_pct=100*len(rows)/total,
        included_scenes=[r['scene_id'] for r in outcomes if r['status']=='included'],excluded_scenes=[r['scene_id'] for r in outcomes if r['status']!='included'],
        planning_seconds=planning,scene_execution_seconds=execution,wall_seconds=perf_counter()-start,metadata_generation_included=False,**FLAGS)

def self_test():
    b=[dict(frame=i+1,selected_bbox_visibility=.8,selected_detected=True,crop_center_x=i*3,processing_ms=10) for i in range(4)]
    r=[dict(frame_id=i,visibility_pct=100,subject_output_area_pct=20,render_ms=2,crop_center_displacement_px=None if i in (0,2) else 1) for i in range(4)]
    c=compare(r,b); assert c['matched_frames']==4 and c['matched_within_scene_steps']==2 and c['baseline_center_displacement_px']==3 and c['advanced_center_displacement_px']==1 and c['baseline_conditional_visibility_pct']==80
    assert compare([],b)['matched_frames']==0
    print('Matched-frame metric self-tests passed')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name,default in [('source','input/test2.mp4'),('metadata','output/semantic_metadata/unified_scene_metadata.json'),('baseline','output/benchmarks/baseline_instrumented/frame_metrics.json'),('baseline-summary','output/benchmarks/baseline_instrumented/summary.json'),('directory','output/benchmarks/scene_tracking')]:
        p.add_argument('--'+name,type=Path,default=Path(default))
    p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test: self_test(); return
    a.directory.mkdir(parents=True,exist_ok=False)
    try: result=benchmark(a)
    except Exception as exc: result=dict(phase='121.3.1.1',benchmark_passed=False,error=f'{type(exc).__name__}: {exc}',**FLAGS)
    save(a.directory/'summary.json',result); print(json.dumps(result,indent=2)); raise SystemExit(not result['benchmark_passed'])

if __name__=='__main__': main()
