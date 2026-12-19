"""119.2: full timeline diagnostic rendering; never production authorization."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import cv2
import numpy as np
from .global_consistency_validator import validate_video
from .geometry_execution_validator import GeometryPlanValidator
from .plan_frame_renderer import render_frame, RESOLUTIONS
from .source_video_verifier import verify_source, fingerprint
from .scene_audio_muxer import mux


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare(report, metadata, ratio, policy):
    require(policy in ('strict', 'fit_blur'), 'Unknown policy')
    audit = validate_video(report, metadata, ratio)
    require(audit['global_consistency_verified'] is True, 'Global validation failed')
    index = {s['scene_id']: s for s in metadata['scenes']}
    jobs = []
    for row in report['scenes']:
        sid = row['scene_id']
        artifacts = row['result']['artifacts']
        intent = artifacts['intent']
        require(not intent.get('ambiguities') and not intent.get('unsupported_requests'), 'Unresolved instruction')
        if row['stage'] == 'planned':
            p, t = (artifacts['recovery'][k] for k in ('plan', 'trajectory'))
            require((p['layout'], p['background_effect']) in (('fit_with_blur','blur'),('single_subject','none')), 'Unsupported renderer configuration')
            g = GeometryPlanValidator().validate_trajectory(t, index[sid], metadata['video_info'])
            require(g.status.value == 'passed', f'Scene {sid}: geometry replay failed')
            jobs.append((row, p, t))
        else:
            require(policy == 'fit_blur' and row['stage'] == 'abstained' and artifacts['decision']['reason'] == 'Incomplete subject geometry' and intent['background_effect'] == 'blur' and intent['layout_preference'] in ('auto','fit_with_blur') and intent['camera_preference'] in ('auto','static'), f'Scene {sid}: unresolved scene blocked')
            jobs.append((row, None, None))
    return jobs, audit


def fit_blur(image, ow, oh):
    # Same full-source composition as the existing renderer, without fake IDs.
    h,w = image.shape[:2]
    if w*oh >= h*ow:
        bw=max(1,round(h*ow/oh)); left=(w-bw)//2
        bg=image[:,left:left+bw]
    else:
        bh=max(1,round(w*oh/ow)); top=(h-bh)//2
        bg=image[top:top+bh,:]
    out=cv2.resize(cv2.GaussianBlur(cv2.resize(bg,(max(1,ow//8),max(1,oh//8))),(0,0),5),(ow,oh))
    scale=min(ow/w,oh/h)
    fw,fh=max(1,round(w*scale)),max(1,round(h*scale))
    fg=cv2.resize(image,(fw,fh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    x,y=(ow-fw)//2,(oh-fh)//2
    out[y:y+fh,x:x+fw]=fg
    return out


def execute(source, report, metadata, output, ratio='9:16', policy='strict', expected_hash=None):
    tick=perf_counter()
    source,output=Path(source),Path(output)
    require(output.suffix.lower()=='.mp4' and output.resolve()!=source.resolve() and not output.exists(), 'New separate MP4 destination required')
    jobs,audit=prepare(report,metadata,ratio,policy)
    verified=verify_source(source,metadata)
    require(verified['source_video_verified'] is True,'Source verification failed')
    digest=verified['source_sha256']
    require(expected_hash is None or digest==expected_hash,'Source fingerprint mismatch')
    info=metadata['video_info']; w,h=info['width'],info['height']; fps=info['fps']; total=info['total_frames']
    ow,oh=RESOLUTIONS[ratio]
    expected={'video_info':dict(width=ow,height=oh,fps=fps,total_frames=total)}
    output.parent.mkdir(parents=True,exist_ok=True)
    records=[]; count=0; fallback=0; transform=0.0
    with TemporaryDirectory(dir=output.parent) as tmp:
        silent=Path(tmp)/'silent.mp4'; final=Path(tmp)/'final.mp4'
        cap=cv2.VideoCapture(str(source)); writer=None
        try:
            writer=cv2.VideoWriter(str(silent),cv2.VideoWriter_fourcc(*'mp4v'),fps,(ow,oh))
            require(cap.isOpened() and writer.isOpened(),'Media initialization failed')
            for row,p,t in jobs:
                a,b=row['start_frame'],row['end_frame']
                require(count==a,'Timeline discontinuity')
                for i in range(a,b):
                    ok,image=cap.read()
                    require(ok and image.shape==(h,w,3) and image.dtype==np.uint8,'Invalid source frame')
                    start=perf_counter()
                    out=fit_blur(image,ow,oh) if p is None else render_frame(image,t['frames'][i-a],p,t)
                    transform+=perf_counter()-start
                    require(out.shape==(oh,ow,3) and out.dtype==np.uint8,'Invalid output frame')
                    writer.write(out); count+=1
                    fallback+=int(p is None)
                records.append(dict(scene_id=row['scene_id'],start_frame=a,end_frame=b,planning_stage=row['stage'],execution_mode='full_source_fallback' if p is None else 'planned',frames_written=b-a))
            require(count==total and not cap.read()[0],'Source timeline mismatch')
        finally:
            cap.release()
            if writer is not None: writer.release()
        v=verify_source(silent,expected)
        require(v['source_video_verified'] is True and fingerprint(source)==digest,'Silent output verification failed')
        # Adapt the verified contiguous full interval to the existing mux contract.
        adapter=dict(phase='118.4.3',scene_id=None,start_frame=0,end_frame_exclusive=total,fps=fps,frames_written=count,width=ow,height=oh,source_sha256=digest,output_sha256=v['source_sha256'],output_video_verified=True)
        audio=mux(source,silent,adapter,final)
        require(all(audio[k] is True for k in ('audio_preserved','stream_timing_verified','video_content_unchanged')) and audio['decoded_video_frames']==total and fingerprint(source)==digest,'Final verification failed')
        require(not output.exists(),'Destination already exists')
        final.replace(output)
    return dict(phase='119.2',stage='diagnostic_completed',policy=policy,diagnostic_execution_passed=True,scenes=records,global_checks=audit['total_checks'],frames_written=count,planned_frames=count-fallback,fallback_frames=fallback,dropped_frames=total-count,width=ow,height=oh,fps=fps,duration_seconds=count/fps,source_sha256=digest,output_sha256=audio['output_sha256'],audio_evidence=audio,render_seconds=transform,processing_seconds=perf_counter()-tick,production_execution_authorized=False,rendering_verified=False,source_identity_verified=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='input/test2.mp4'); p.add_argument('--report',default='output/unified_pipeline_replay.json'); p.add_argument('--metadata',default='output/semantic_metadata/unified_scene_metadata.json'); p.add_argument('--ratio',default='9:16',choices=RESOLUTIONS); p.add_argument('--policy',default='strict',choices=['strict','fit_blur']); p.add_argument('--output',default='output/full_video_diagnostic.mp4'); p.add_argument('--audit',default='output/full_video_execution.json'); a=p.parse_args()
    paths=[Path(x).resolve() for x in (a.source,a.report,a.metadata,a.output,a.audit)]
    require(len(set(paths))==5 and not paths[4].exists(),'Distinct paths and new audit destination required')
    try:
        r=json.loads(paths[1].read_text(encoding='utf-8-sig')); m=json.loads(paths[2].read_text(encoding='utf-8-sig'))
        require(r['phase']=='119.1' and r['stage']=='diagnostic_completed' and r['source_preserved'] is True and all(r[k] is False for k in ('production_execution_authorized','rendering_verified','source_identity_verified')),'Verified unified diagnostic report required')
        result=execute(paths[0],r['planning_report'],m,paths[3],a.ratio,a.policy,r['source_sha256'])
    except Exception as exc:
        result=dict(phase='119.2',stage='failed_or_blocked',error=f'{type(exc).__name__}: {exc}',diagnostic_execution_passed=False,production_execution_authorized=False,rendering_verified=False,source_identity_verified=False)
    paths[4].parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=paths[4].parent) as tmp:
        f=Path(tmp)/'report.json'; f.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8'); f.replace(paths[4])
    print({k:v for k,v in result.items() if k not in ('scenes','audio_evidence')})
    return 0 if result['diagnostic_execution_passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
