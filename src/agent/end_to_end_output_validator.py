"""119.5: Independent diagnostic media audit; requires FFmpeg and FFprobe."""
import argparse
import hashlib
import json
import math
import subprocess
import time
from array import array
from fractions import Fraction
from pathlib import Path

RESOLUTIONS = {'9:16': (1080, 1920), '16:9': (1920, 1080),
               '1:1': (1080, 1080), '4:5': (1080, 1350)}
FLAGS = ('production_execution_authorized', 'rendering_verified', 'source_identity_verified')

def run(*args):
    return subprocess.run(args, check=True, capture_output=True, timeout=180).stdout

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def probe(path):
    data = json.loads(run('ffprobe', '-v', 'error', '-show_streams', '-of', 'json', str(path)))
    video, audio = ([s for s in data['streams'] if s['codec_type'] == kind] for kind in ('video', 'audio'))
    if len(video) != 1 or len(audio) != 1:
        raise ValueError('Exactly one video and audio stream required')
    v, a = video[0], audio[0]
    frames = json.loads(run('ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_frames', '-show_entries', 'frame=best_effort_timestamp_time,width,height', '-of', 'json', str(path)))['frames']
    # Decode the entire video, treating decoder errors as failures.
    run('ffmpeg', '-v', 'error', '-xerror', '-nostdin', '-i', str(path), '-map', '0:v:0', '-an', '-f', 'null', '-')
    pcm = array('h')
    pcm.frombytes(run('ffmpeg', '-v', 'error', '-xerror', '-nostdin', '-i', str(path), '-map', '0:a:0', '-ac', '1', '-ar', '16000', '-f', 's16le', '-'))
    fps = float(Fraction(v['avg_frame_rate']))
    pts = [float(f['best_effort_timestamp_time']) for f in frames]
    return {'width': v['width'], 'height': v['height'], 'fps': fps,
            'frames': len(frames), 'video_duration': float(v['duration']),
            'audio_duration': float(a['duration']), 'audio_codec': a['codec_name'],
            'audio_start': float(a['start_time']), 'video_start': float(v['start_time']),
            'decoded_audio_seconds': len(pcm)/16000,
            'frame_dimensions_valid': all((f['width'], f['height']) == (v['width'], v['height']) for f in frames),
            'max_pts_error': max((abs(p-i/fps) for i,p in enumerate(pts)), default=math.inf)}, pcm

def correlation(a, b):
    # Zero-lag Pearson correlation on common decoded mono samples.
    n = min(len(a), len(b))
    if n < 2: return None
    a, b = a[:n], b[:n]
    ma, mb = sum(a)/n, sum(b)/n
    aa = sum((x-ma)**2 for x in a); bb = sum((y-mb)**2 for y in b)
    if not aa or not bb: return None
    return sum((x-ma)*(y-mb) for x,y in zip(a,b))/math.sqrt(aa*bb)

def validate(source, output, report):
    start = time.perf_counter(); checks = {}; result = {}
    def check(name, value): checks[name] = bool(value)
    try:
        if len({source.resolve(), output.resolve(), report.resolve()}) != 3:
            raise ValueError('Distinct input paths required')
        hashes = [digest(p) for p in (source, output, report)]
        data = json.loads(report.read_text(encoding='utf-8')); e = data['execution']; p = data['planning_report']; a = e['audio_evidence']
        s, spcm = probe(source); o, opcm = probe(output)
        result.update(source=s, output=o, source_sha256=hashes[0], output_sha256=hashes[1], report_sha256=hashes[2])
        n = s['frames']; fps = s['fps']; duration = n/fps; tol = .05
        check('diagnostic_stage', data['stage'] == e['stage'] == 'diagnostic_completed' and e['diagnostic_execution_passed'] is True)
        check('safety_flags', all(d.get(k) is False for d in (data,e,a) for k in FLAGS))
        check('source_hash', hashes[0] == e['source_sha256'] == a['source_sha256'])
        check('output_hash', hashes[1] == e['output_sha256'] == a['output_sha256'])
        check('resolution', (o['width'],o['height']) == RESOLUTIONS[data['aspect_ratio']] == (e['width'],e['height']))
        check('frame_dimensions', s['frame_dimensions_valid'] and o['frame_dimensions_valid'])
        check('frame_count', n > 0 and n == o['frames'] == e['frames_written'] == p['total_frames'] == a['decoded_video_frames'])
        check('fps', abs(o['fps']-fps)<1e-6 and abs(e['fps']-fps)<1e-6)
        check('timestamps', max(s['max_pts_error'],o['max_pts_error']) <= .001)
        check('video_duration', all(abs(x-duration)<=tol for x in (s['video_duration'],o['video_duration'],e['duration_seconds'])))
        check('stream_origins', max(abs(x) for x in (s['audio_start'],s['video_start'],o['audio_start'],o['video_start'])) <= .001)
        check('audio_duration', all(abs(x-duration)<=tol for x in (s['audio_duration'],o['audio_duration'],s['decoded_audio_seconds'],o['decoded_audio_seconds'])))
        check('audio_report', abs(o['audio_duration']-a['audio_duration_seconds'])<=tol and abs(o['decoded_audio_seconds']-a['decoded_audio_seconds'])<=tol and o['audio_codec']==a['audio_codec'])
        corr = correlation(spcm,opcm); result['audio_correlation']=corr
        check('audio_similarity', corr is not None and corr >= .95)
        cursor=planned=fallback=0; valid=True; ids=set()
        rows=e['scenes']; plans=p['scenes']
        for row, plan in zip(rows,plans):
            lo,hi=row['start_frame'],row['end_frame']; mode=row['execution_mode']; sid=row['scene_id']
            valid &= lo==cursor and hi>lo and row['frames_written']==hi-lo and sid not in ids
            valid &= (sid,lo,hi,row['planning_stage']) == (plan['scene_id'],plan['start_frame'],plan['end_frame'],plan['stage'])
            ids.add(sid); cursor=hi
            if mode=='planned' and plan['stage']=='planned': planned+=hi-lo
            elif mode=='full_source_fallback' and plan['stage']=='abstained' and data['policy']=='fit_blur' and data['background_effect']=='blur' and plan['reason']=='Incomplete subject geometry': fallback+=hi-lo
            else: valid=False
        check('scene_continuity', valid and len(rows)==len(plans)==p['total_scenes'] and cursor==n)
        check('frame_accounting', planned==e['planned_frames']==p['planned_frames'] and fallback==e['fallback_frames'] and planned+fallback==n and e['dropped_frames']==0)
        check('inputs_unchanged', hashes==[digest(q) for q in (source,output,report)])
    except Exception as exc:
        result['error']=f'{type(exc).__name__}: {exc}'
        checks['audit_completed']=False
    result.update(phase='119.5',checks=checks,total_checks=len(checks),passed_checks=sum(checks.values()),audit_passed=bool(checks) and all(checks.values()),processing_seconds=time.perf_counter()-start,**dict.fromkeys(FLAGS,False))
    return result

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--source',type=Path,default=Path('input/test2.mp4')); parser.add_argument('--directory',type=Path,default=Path('output/aspect_ratio_integration_119_4')); parser.add_argument('--audit',type=Path,default=Path('output/end_to_end_output_validation.json')); args=parser.parse_args()
    if args.audit.exists(): parser.error('Choose a new audit destination')
    cases={k:validate(args.source,args.directory/f'{k}.mp4',args.directory/f'{k}.json') for k in ('A1','A3')}
    report={'phase':'119.5','cases':cases,'audit_passed':all(x['audit_passed'] for x in cases.values()),'total_checks':sum(x['total_checks'] for x in cases.values()),'passed_checks':sum(x['passed_checks'] for x in cases.values()),**dict.fromkeys(FLAGS,False)}
    args.audit.parent.mkdir(parents=True,exist_ok=True)
    with args.audit.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2,allow_nan=False)
    print({k:v for k,v in report.items() if k!='cases'})
    return 0 if report['audit_passed'] else 1

if __name__=='__main__': raise SystemExit(main())
