"""118.4.4: diagnostic scene audio muxing; no production authorization."""
import argparse
import json
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from .source_video_verifier import fingerprint, verify_source


def run(args):
    return subprocess.run(args, check=True, capture_output=True, timeout=180).stdout


def probe(path):
    return json.loads(run(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(path)]))


def stream(info, kind):
    matches = [s for s in info['streams'] if s['codec_type']==kind]
    if len(matches)!=1:
        raise ValueError(f'Expected exactly one {kind} stream; found {len(matches)}')
    return matches[0]


def mux(source, video, report, output):
    tick=perf_counter()
    source,video,output=map(Path,(source,video,output))
    if output.suffix.lower()!='.mp4' or output.resolve() in {source.resolve(),video.resolve()}:
        raise ValueError('Separate MP4 output required')
    if report['phase']!='118.4.3' or report['output_video_verified'] is not True:
        raise ValueError('Verified scene writer report required')
    a,b,fps=report['start_frame'],report['end_frame_exclusive'],report['fps']
    if type(a)!=int or type(b)!=int or not 0<=a<b or not math.isfinite(fps) or fps<=0 or report['frames_written']!=b-a:
        raise ValueError('Invalid scene timeline')
    start,duration=a/fps,(b-a)/fps
    sh,vh=fingerprint(source),fingerprint(video)
    if sh!=report['source_sha256'] or vh!=report['output_sha256']:
        raise ValueError('Input fingerprint mismatch')
    si,vi=probe(source),probe(video)
    sa,sv=stream(si,'audio'),stream(si,'video')
    vv=stream(vi,'video')
    if any(s['codec_type']=='audio' for s in vi['streams']):
        raise ValueError('Expected silent rendered input')
    # Restrict initial implementation to zero-origin, constant-rate sources.
    from fractions import Fraction
    if abs(float(Fraction(sv['avg_frame_rate']))-fps)>0.01 or sv['avg_frame_rate']!=sv['r_frame_rate']:
        raise ValueError('Source frame rate unsupported')
    if any(abs(float(s['start_time']))>0.001 for s in (sa,sv,vv)):
        raise ValueError('Nonzero stream origin unsupported')
    audio_duration = float(sa['duration'])
    padding_limit = min(1 / fps, 0.05)
    if not math.isfinite(audio_duration) or audio_duration <= start:
        raise ValueError('Source audio does not cover scene start')
    shortage = max(0.0, start + duration - audio_duration)
    if shortage > padding_limit + 1e-9:
        raise ValueError('Source audio shortage exceeds padding limit')
    expected={'video_info':{'width':report['width'],'height':report['height'],'fps':fps,'total_frames':b-a}}
    if not verify_source(video,expected)['source_video_verified']:
        raise ValueError('Rendered input verification failed')
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        temp=Path(tmp)/'mux.mp4'
        run(['ffmpeg','-v','error','-nostdin','-y','-i',str(video),'-ss',f'{start:.9f}','-i',str(source),'-map','0:v:0','-map','1:a:0','-c:v','copy','-af','apad','-c:a','aac','-b:a','192k','-t',f'{duration:.9f}',str(temp)])
        oi=probe(temp); oa,ov=stream(oi,'audio'),stream(oi,'video')
        tolerance=max(1/fps,0.05)
        ad,vd=float(oa['duration']),float(ov['duration'])
        if any(not math.isfinite(x) for x in (ad,vd)) or max(abs(ad-duration),abs(vd-duration),abs(ad-vd))>tolerance or abs(float(oa['start_time'])-float(ov['start_time']))>tolerance:
            raise ValueError('Output timing mismatch')
        result=verify_source(temp,expected)
        if not result['source_video_verified']:
            raise ValueError('Muxed video verification failed')
        pcm=run(['ffmpeg','-v','error','-xerror','-nostdin','-i',str(temp),'-map','0:a:0','-f','s16le','-ac','1','-ar','16000','-'])
        if not pcm or abs(len(pcm)/32000-duration)>tolerance:
            raise ValueError('Decoded audio duration mismatch')
        # Compare decoded video hashes before and after muxing.
        def video_hash(p):
            return run(['ffmpeg','-v','error','-i',str(p),'-map','0:v:0','-f','hash','-hash','sha256','-'])
        if video_hash(video)!=video_hash(temp):
            raise ValueError('Video content changed during muxing')
        if fingerprint(source)!=sh or fingerprint(video)!=vh:
            raise ValueError('Inputs changed during muxing')
        temp.replace(output)
    return dict(phase='118.4.4',scene_id=report['scene_id'],audio_start_seconds=start,expected_duration_seconds=duration,audio_duration_seconds=ad,video_duration_seconds=vd,duration_difference_seconds=abs(ad-vd),timing_tolerance_seconds=tolerance,decoded_audio_seconds=len(pcm)/32000,decoded_video_frames=result['decoded_frames'],audio_codec=oa['codec_name'],source_sha256=sh,rendered_input_sha256=vh,output_sha256=result['source_sha256'],audio_preserved=True,source_audio_duration_seconds=audio_duration,nominal_audio_shortage_seconds=shortage,audio_padding_limit_seconds=padding_limit,audio_padding_filter_enabled=True,stream_timing_verified=True,video_content_unchanged=True,source_identity_verified=False,production_execution_authorized=False,rendering_verified=False,processing_seconds=perf_counter()-tick)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='input/test2.mp4'); p.add_argument('--video',default='output/scene_render_preview.mp4'); p.add_argument('--report',default='output/scene_render_preview.json'); p.add_argument('--output',default='output/scene_audio_preview.mp4')
    a=p.parse_args(); dest=Path(a.output).with_suffix('.json')
    if {Path(a.output).resolve(),dest.resolve()} & {Path(x).resolve() for x in (a.source,a.video,a.report)}:
        raise ValueError('Output conflicts with input')
    try:
        r=mux(a.source,a.video,json.loads(Path(a.report).read_text(encoding='utf-8')),a.output)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(e.stderr.decode(errors='replace')) from e
    dest.write_text(json.dumps(r,indent=2),encoding='utf-8'); print(r)

if __name__=='__main__': main()
