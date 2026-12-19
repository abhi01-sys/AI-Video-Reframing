"""118.4.2: isolated frame rendering, not production authorization."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter
import unittest
import cv2
import numpy as np

RESOLUTIONS = {'9:16': (1080,1920), '16:9': (1920,1080),
               '1:1': (1080,1080), '4:5': (1080,1350)}


def box(value, w, h):
    if not isinstance(value, list) or len(value)!=4 or any(type(x) is not int for x in value):
        raise ValueError('Expected integer XYXY coordinates')
    x,y,r,b=value
    if not (0<=x<r<=w and 0<=y<b<=h):
        raise ValueError('Invalid viewport bounds')
    return x,y,r,b


def render_frame(image, frame, plan, trajectory):
    """Render one frame; caller is responsible for source/frame identity."""
    w,h=trajectory['source_width'],trajectory['source_height']
    if image.shape!=(h,w,3) or image.dtype!=np.uint8:
        raise ValueError('Invalid source frame')
    ratio=plan['aspect_ratio']; ow,oh=RESOLUTIONS[ratio]
    mode=plan['layout']; effect=plan['background_effect']
    if trajectory['aspect_ratio']!=ratio or trajectory['planning_mode']!=mode or frame['layout']!=mode:
        raise ValueError('Layout or ratio mismatch')
    ids=plan['selected_objects']
    if len(ids)!=1 or trajectory['selected_objects']!=ids or frame['selected_objects']!=ids:
        raise ValueError('Only consistent single-subject plans supported')
    if len(frame['viewports'])!=1:
        raise ValueError('Expected one viewport')
    vp=frame['viewports'][0]
    if vp['object_ids']!=ids:
        raise ValueError('Viewport assignment mismatch')
    x,y,r,b=box(vp['crop_bbox'],w,h)
    sx,sy,sr,sb=box(frame['subject_bboxes'][ids[0]],w,h)
    if not (x<=sx and y<=sy and r>=sr and b>=sb):
        raise ValueError('Subject outside viewport')
    if mode=='single_subject' and effect=='none':
        if (r-x)*oh!=(b-y)*ow:
            raise ValueError('Crop aspect ratio mismatch')
        out=cv2.resize(image[y:b,x:r],(ow,oh),interpolation=cv2.INTER_LINEAR)
    elif mode=='fit_with_blur' and effect=='blur':
        if (x,y,r,b)!=(0,0,w,h):
            raise ValueError('Full-source viewport required')
        # Cover background using a centered crop before resizing.
        if w*oh>=h*ow:
            bw=max(1,round(h*ow/oh)); left=(w-bw)//2
            bg=image[:,left:left+bw]
        else:
            bh=max(1,round(w*oh/ow)); top=(h-bh)//2
            bg=image[top:top+bh,:]
        small=cv2.resize(bg,(max(1,ow//8),max(1,oh//8)))
        small=cv2.GaussianBlur(small,(0,0),5)
        out=cv2.resize(small,(ow,oh))
        scale=min(ow/w,oh/h)
        fw,fh=max(1,round(w*scale)),max(1,round(h*scale))
        fg=cv2.resize(image,(fw,fh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
        left,top=(ow-fw)//2,(oh-fh)//2
        out[top:top+fh,left:left+fw]=fg
    else:
        raise ValueError('Unsupported layout/effect combination')
    if out.shape!=(oh,ow,3) or out.dtype!=np.uint8:
        raise ValueError('Invalid output frame')
    return out


def preview(source, report, scene_id, output):
    """Sequentially decode to one planned frame; write diagnostic PNG only."""
    from .source_video_verifier import fingerprint
    start=perf_counter()
    rows=[s for s in report['scenes'] if s['scene_id']==scene_id]
    if len(rows)!=1 or rows[0]['stage']!='planned':
        raise ValueError('Scene not uniquely planned')
    row=rows[0]; recovery=row['result']['artifacts']['recovery']
    plan,t=recovery['plan'],recovery['trajectory']
    if recovery['geometry_recovery_verified'] is not True or plan['scene_id']!=scene_id or t['scene_id']!=scene_id:
        raise ValueError('Geometry recovery or scene mismatch')
    frames=t['frames']; ids=[f['frame_id'] for f in frames]
    if ids!=list(range(row['start_frame'],row['end_frame'])) or not ids:
        raise ValueError('Invalid frame sequence')
    f=frames[len(frames)//2]; digest=fingerprint(Path(source))
    cap=cv2.VideoCapture(str(source))
    try:
        if not cap.isOpened(): raise ValueError('Decoder unavailable')
        for _ in range(f['frame_id']+1):
            ok,image=cap.read()
            if not ok: raise ValueError('Source frame unavailable')
        out=render_frame(image,f,plan,t)
    finally:
        cap.release()
    if fingerprint(Path(source))!=digest: raise ValueError('Source changed')
    output=Path(output)
    if output.suffix.lower()!='.png' or output.resolve()==Path(source).resolve():
        raise ValueError('Diagnostic PNG destination required')
    output.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(output),out): raise OSError('PNG write failed')
    decoded=cv2.imread(str(output))
    if decoded is None or not np.array_equal(decoded,out): raise OSError('PNG roundtrip failed')
    return {'phase':'118.4.2','scene_id':scene_id,'frame_id':f['frame_id'],
            'layout':plan['layout'],'output_shape':list(out.shape),'source_sha256':digest,
            'preview_verified':True,'source_identity_verified':False,
            'production_execution_authorized':False,'rendering_verified':False,
            'processing_seconds':perf_counter()-start}


class Tests(unittest.TestCase):
    def setUp(self):
        self.image=np.full((90,160,3),120,np.uint8)
        self.p={'aspect_ratio':'9:16','layout':'fit_with_blur','background_effect':'blur','selected_objects':['a']}
        self.t={'source_width':160,'source_height':90,'aspect_ratio':'9:16','planning_mode':'fit_with_blur','selected_objects':['a']}
        self.f={'layout':'fit_with_blur','selected_objects':['a'],'subject_bboxes':{'a':[60,20,90,70]},'viewports':[{'object_ids':['a'],'crop_bbox':[0,0,160,90]}]}
    def render(self): return render_frame(self.image,self.f,self.p,self.t)
    def test_blur(self):
        out=self.render(); self.assertEqual(out.shape,(1920,1080,3)); self.assertTrue(np.all(out==120))
    def test_crop(self):
        self.p.update(layout='single_subject',background_effect='none'); self.t['planning_mode']=self.f['layout']='single_subject'
        self.f['viewports'][0]['crop_bbox']=[55,5,100,85]
        self.assertEqual(self.render().shape,(1920,1080,3))
    def test_bounds(self):
        self.f['viewports'][0]['crop_bbox']=[-1,0,160,90]
        with self.assertRaises(ValueError): self.render()
    def test_missing_subject(self):
        self.f['subject_bboxes']['a']=None
        with self.assertRaises(ValueError): self.render()
    def test_effect(self):
        self.p['background_effect']='remove'
        with self.assertRaises(ValueError): self.render()
    def test_assignment(self):
        self.f['viewports'][0]['object_ids']=['b']
        with self.assertRaises(ValueError): self.render()
    def test_partial_fit(self):
        self.f['viewports'][0]['crop_bbox']=[10,0,160,90]
        with self.assertRaises(ValueError): self.render()


def main():
    p=argparse.ArgumentParser(); p.add_argument('--self-test',action='store_true'); p.add_argument('--source',default='input/test2.mp4'); p.add_argument('--report',default='output/intent_reuse_result.json'); p.add_argument('--scene',type=int,default=2); p.add_argument('--output',default='output/renderer_preview.png'); a=p.parse_args()
    if a.self_test:
        unittest.main(argv=['renderer'],verbosity=2); return
    result=preview(a.source,json.loads(Path(a.report).read_text(encoding='utf-8')),a.scene,a.output)
    Path(a.output).with_suffix('.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); print(result)

if __name__=='__main__': main()
