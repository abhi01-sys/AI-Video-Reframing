"""118.4.3: diagnostic single-scene MP4, without production authorization."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import unittest
import cv2
import numpy as np
from .plan_frame_renderer import render_frame, RESOLUTIONS
from .source_video_verifier import verify_source, fingerprint


def write_scene(source, report, metadata, scene_id, output):
    started = perf_counter()
    source, output = Path(source), Path(output)
    if output.suffix.lower() != '.mp4' or output.resolve() == source.resolve():
        raise ValueError('Separate MP4 destination required')
    rows = [s for s in report['scenes'] if s['scene_id'] == scene_id]
    if len(rows) != 1 or rows[0]['stage'] != 'planned':
        raise ValueError('Scene not uniquely planned')
    row = rows[0]
    rec = row['result']['artifacts']['recovery']
    plan, t = rec['plan'], rec['trajectory']
    if rec['geometry_recovery_verified'] is not True or plan['scene_id'] != scene_id or t['scene_id'] != scene_id:
        raise ValueError('Geometry recovery or scene mismatch')
    info = metadata['video_info']
    matches = [s for s in metadata['scenes'] if s['scene_id'] == scene_id]
    a, b = row['start_frame'], row['end_frame']
    if len(matches) != 1 or (a,b) != (matches[0]['start_frame'],matches[0]['end_frame']):
        raise ValueError('Metadata scene interval mismatch')
    frames = t['frames']
    if not 0 <= a < b <= info['total_frames'] or [f['frame_id'] for f in frames] != list(range(a,b)):
        raise ValueError('Invalid frame sequence')
    if (t['source_width'],t['source_height'],t['fps']) != (info['width'],info['height'],info['fps']):
        raise ValueError('Trajectory metadata mismatch')
    verification = verify_source(source, metadata)
    if not verification['source_video_verified']:
        raise ValueError('Source verification failed')
    digest = verification['source_sha256']
    w,h = RESOLUTIONS[plan['aspect_ratio']]
    fps = info['fps']
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        temp = Path(tmp)/'scene.mp4'
        cap = cv2.VideoCapture(str(source))
        writer = None
        count = 0
        render_seconds = 0.0
        try:
            if not cap.isOpened(): raise OSError('Source decoder unavailable')
            writer = cv2.VideoWriter(str(temp),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
            if not writer.isOpened(): raise OSError('MP4 writer unavailable')
            for idx in range(b):
                ok,image = cap.read()
                if not ok: raise OSError(f'Missing source frame {idx}')
                if idx < a: continue
                tick = perf_counter()
                out = render_frame(image,frames[idx-a],plan,t)
                render_seconds += perf_counter()-tick
                writer.write(out)
                count += 1
        finally:
            cap.release()
            if writer is not None: writer.release()
        # Decode the encoded file independently; MP4 is lossy.
        result = verify_source(temp, {'video_info':{'width':w,'height':h,'fps':fps,'total_frames':b-a}})
        if not result['source_video_verified'] or count != b-a:
            raise OSError('Output round-trip verification failed')
        if fingerprint(source) != digest: raise OSError('Source changed during rendering')
        temp.replace(output)
    return dict(phase='118.4.3',scene_id=scene_id,start_frame=a,end_frame_exclusive=b,
                frames_written=count,decoded_output_frames=result['decoded_frames'],
                invalid_output_frames=result['invalid_frames'],width=w,height=h,fps=fps,
                nominal_duration_seconds=count/fps,codec_requested='mp4v',
                source_sha256=digest,output_sha256=result['source_sha256'],
                output_checks=result['checks'],output_video_verified=True,
                render_seconds=render_seconds,processing_seconds=perf_counter()-started,
                audio_preserved=False,source_identity_verified=False,
                production_execution_authorized=False,rendering_verified=False)


class Tests(unittest.TestCase):
    def test_roundtrip_and_rejection(self):
        with TemporaryDirectory() as tmp:
            src=Path(tmp)/'source.mp4'; dst=Path(tmp)/'out.mp4'
            wr=cv2.VideoWriter(str(src),cv2.VideoWriter_fourcc(*'mp4v'),30,(160,90))
            self.assertTrue(wr.isOpened())
            try:
                for i in range(4): wr.write(np.full((90,160,3),i*50,np.uint8))
            finally: wr.release()
            p=dict(scene_id=2,aspect_ratio='9:16',layout='fit_with_blur',background_effect='blur',selected_objects=['a'])
            t=dict(scene_id=2,source_width=160,source_height=90,fps=30,aspect_ratio='9:16',planning_mode='fit_with_blur',selected_objects=['a'],frames=[dict(frame_id=i,layout='fit_with_blur',selected_objects=['a'],subject_bboxes={'a':[60,20,90,70]},viewports=[dict(object_ids=['a'],crop_bbox=[0,0,160,90])]) for i in range(1,4)])
            row=dict(scene_id=2,start_frame=1,end_frame=4,stage='planned',result={'artifacts':{'recovery':dict(plan=p,trajectory=t,geometry_recovery_verified=True)}})
            report={'scenes':[row]}; meta={'video_info':dict(width=160,height=90,fps=30,total_frames=4),'scenes':[dict(scene_id=2,start_frame=1,end_frame=4)]}
            r=write_scene(src,report,meta,2,dst)
            self.assertEqual(r['decoded_output_frames'],3)
            self.assertTrue(r['output_video_verified']); self.assertFalse(r['production_execution_authorized'])
            digest=fingerprint(dst)
            row['stage']='abstained'
            with self.assertRaises(ValueError): write_scene(src,report,meta,2,dst)
            row['stage']='planned'; t['frames'][1]['frame_id']=99
            with self.assertRaises(ValueError): write_scene(src,report,meta,2,dst)
            self.assertEqual(fingerprint(dst),digest)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--self-test',action='store_true'); p.add_argument('--source',default='input/test2.mp4'); p.add_argument('--scene',type=int,default=2)
    p.add_argument('--report',default='output/intent_reuse_result.json'); p.add_argument('--metadata',default='output/semantic_metadata/unified_scene_metadata.json'); p.add_argument('--output',default='output/scene_render_preview.mp4')
    a=p.parse_args()
    if a.self_test: unittest.main(argv=['writer'],verbosity=2); return
    dest=Path(a.output).with_suffix('.json')
    if dest.resolve() in {Path(x).resolve() for x in (a.source,a.report,a.metadata)}: raise ValueError('Report destination conflicts with input')
    r=write_scene(a.source,json.loads(Path(a.report).read_text(encoding='utf-8')),json.loads(Path(a.metadata).read_text(encoding='utf-8')),a.scene,a.output)
    dest.write_text(json.dumps(r,indent=2),encoding='utf-8'); print(r)

if __name__=='__main__': main()
