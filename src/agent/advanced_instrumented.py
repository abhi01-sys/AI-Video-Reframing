"""121.2: diagnostic benchmark using existing planner and executor, no production authorization."""
import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter
from unittest.mock import patch


def measure_frame(frame, plan, trajectory, ow, oh):
    w,h=trajectory['source_width'],trajectory['source_height']
    x,y,r,b=frame['viewports'][0]['crop_bbox']
    sid=plan['selected_objects'][0]
    a,c,d,e=frame['subject_bboxes'][sid]
    overlap=max(0,min(r,d)-max(x,a))*max(0,min(b,e)-max(y,c))
    visibility=100*overlap/((d-a)*(e-c))
    if plan['layout']=='fit_with_blur':
        scale=min(ow/w,oh/h)
        sx,sy=round(w*scale)/w,round(h*scale)/h
    else:
        sx,sy=ow/(r-x),oh/(b-y)
    return dict(subject_id=sid,geometry_available=True,layout=plan['layout'],
                viewport=[x,y,r,b],visibility_pct=visibility,
                foreground_scale_x=sx,foreground_scale_y=sy,
                subject_output_area_pct=100*overlap*sx*sy/(ow*oh))


def benchmark(source, metadata, directory, instruction):
    from . import full_video_execution as executor
    from .unified_agent_pipeline import fresh_plan
    from .source_video_verifier import fingerprint
    from .end_to_end_output_validator import validate
    start=perf_counter(); digest=fingerprint(source)
    t=perf_counter(); report=fresh_plan(metadata,instruction,'9:16'); planning=perf_counter()-t
    if report.get('instruction')!=instruction:
        raise ValueError('Instruction mismatch')
    rows=[]; ow,oh=executor.RESOLUTIONS['9:16']
    original_render=executor.render_frame; original_fit=executor.fit_blur
    def render(image,frame,plan,trajectory):
        t=perf_counter(); out=original_render(image,frame,plan,trajectory); elapsed=perf_counter()-t
        row=measure_frame(frame,plan,trajectory,ow,oh)
        row.update(frame_id=frame['frame_id'],scene_id=plan['scene_id'],render_ms=elapsed*1000,fallback=False)
        if row['frame_id']!=len(rows): raise ValueError('Frame order mismatch')
        rows.append(row); return out
    def fit(image,width,height):
        t=perf_counter(); out=original_fit(image,width,height); elapsed=perf_counter()-t
        h,w=image.shape[:2]; scale=min(width/w,height/h)
        rows.append(dict(frame_id=len(rows),scene_id=None,subject_id=None,geometry_available=False,
                         layout='fit_with_blur',viewport=[0,0,w,h],visibility_pct=None,
                         foreground_scale_x=round(w*scale)/w,foreground_scale_y=round(h*scale)/h,
                         subject_output_area_pct=None,render_ms=elapsed*1000,fallback=True))
        return out
    output=directory/'advanced_final.mp4'
    t=perf_counter()
    with patch.object(executor,'render_frame',render),patch.object(executor,'fit_blur',fit):
        execution=executor.execute(source,report,metadata,output,'9:16','fit_blur',digest)
    execution_seconds=perf_counter()-t
    if len(rows)!=execution['frames_written']: raise ValueError('Metric count mismatch')
    for scene in execution['scenes']:
        for i in range(scene['start_frame'],scene['end_frame']):
            if rows[i]['scene_id'] not in (None,scene['scene_id']): raise ValueError('Scene mismatch')
            rows[i]['scene_id']=scene['scene_id']
    for i,row in enumerate(rows):
        row['crop_displacement_x_px']=None if not i else abs(row['viewport'][0]-rows[i-1]['viewport'][0])
        row['scene_boundary']=bool(i and row['scene_id']!=rows[i-1]['scene_id'])
    audit_path=directory/'execution.json'
    audit_path.write_text(json.dumps(dict(stage='diagnostic_completed',aspect_ratio='9:16',background_effect='blur',policy='fit_blur',planning_report=report,execution=execution,production_execution_authorized=False,rendering_verified=False,source_identity_verified=False),indent=2,allow_nan=False),encoding='utf-8')
    t=perf_counter(); audit=validate(source,output,audit_path); validation=perf_counter()-t
    if audit['audit_passed'] is not True or fingerprint(source)!=digest: raise ValueError('Independent validation failed')
    known=[r for r in rows if r['geometry_available']]
    def mean(values): return statistics.mean(values) if values else None
    summary=dict(phase='121.2.2',benchmark_passed=True,frames=len(rows),source_sha256=digest,source_preserved=True,
        geometry_available_frames=len(known),geometry_availability_pct=100*len(known)/len(rows),
        mean_planned_bbox_visibility_pct=mean([r['visibility_pct'] for r in known]),visibility_sample_count=len(known),
        mean_subject_output_area_pct=mean([r['subject_output_area_pct'] for r in known]),fallback_frames=sum(r['fallback'] for r in rows),
        layout_counts={k:sum(r['layout']==k for r in rows) for k in sorted({r['layout'] for r in rows})},
        mean_crop_displacement_x_px=mean([r['crop_displacement_x_px'] for r in rows[1:]]),
        mean_within_scene_displacement_x_px=mean([r['crop_displacement_x_px'] for r in rows[1:] if not r['scene_boundary']]),
        mean_render_ms=mean([r['render_ms'] for r in rows]),planning_seconds=planning,execution_seconds=execution_seconds,
        validation_seconds=validation,wall_seconds=perf_counter()-start,metadata_generation_included=False,
        production_execution_authorized=False,rendering_verified=False,source_identity_verified=False)
    (directory/'frame_metrics.json').write_text(json.dumps(rows,indent=2,allow_nan=False),encoding='utf-8')
    (directory/'validation.json').write_text(json.dumps(audit,indent=2,allow_nan=False),encoding='utf-8')
    return summary


def self_test():
    f={'viewports':[{'crop_bbox':[0,0,160,90]}],'subject_bboxes':{'a':[40,20,80,60]}}
    p={'selected_objects':['a'],'layout':'fit_with_blur'}; t={'source_width':160,'source_height':90}
    r=measure_frame(f,p,t,1080,1920)
    assert r['visibility_pct']==100 and r['foreground_scale_x']==6.75
    p['layout']='single_subject'; f['viewports'][0]['crop_bbox']=[60,0,105,80]
    assert measure_frame(f,p,t,1080,1920)['visibility_pct']==50
    print('Geometry metric self-tests passed')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('input/test2.mp4'))
    p.add_argument('--metadata',type=Path,default=Path('output/semantic_metadata/unified_scene_metadata.json'))
    p.add_argument('--directory',type=Path,default=Path('output/benchmarks/advanced_instrumented'))
    p.add_argument('--instruction',default='Keep the main person visible in 9:16 format using a blurred background')
    p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test: self_test(); return
    metadata=json.loads(a.metadata.read_text(encoding='utf-8-sig'))
    a.directory.mkdir(parents=True,exist_ok=False)
    try: result=benchmark(a.source,metadata,a.directory,a.instruction)
    except Exception as exc: result=dict(phase='121.2.2',benchmark_passed=False,error=f'{type(exc).__name__}: {exc}',production_execution_authorized=False,rendering_verified=False,source_identity_verified=False)
    (a.directory/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,indent=2)); raise SystemExit(not result['benchmark_passed'])

if __name__=='__main__': main()
