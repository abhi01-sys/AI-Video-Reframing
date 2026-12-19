"""121.3.1.3.5.4: Unit tests plus optional real FFmpeg integration smoke test."""
import argparse
from copy import deepcopy
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import json
from PIL import Image
from adaptive_frame_renderer import render_frame
from policy_geometry_validator import authorize, PRESETS, validate_frame
from mixed_layout_trajectory import build_plan, load
from full_video_diagnostic import execute
from output_audio_verifier import run, sha256

SIZE=(160,96)
OUT=(54,96)
def crop_job(i=0):
    return dict(frame_id=i,scene_id=1,decision="crop_candidate",layout="single_subject",
                background_effect="none",bbox=[48,0,108,96],viewport=[51,0,105,96],visibility=.9)

def fallback_job(i=0):
    return dict(frame_id=i,scene_id=1,decision="fallback_candidate",layout="fit_with_blur",
                background_effect="blur",bbox=None,viewport=[0,0,160,96],visibility=None)

class FrameTests(unittest.TestCase):
    def setUp(self):
        self.image=Image.new("RGB",SIZE,(35,100,170))
        for x in range(40,110):
            for y in range(96): self.image.putpixel((x,y),(x,y,40))
        self.strict=authorize()
        self.balanced=authorize("balanced",allow_partial=True)
        self.flex=authorize("flexible",allow_partial=True,allow_fallback=True)

    def test_authorization(self):
        for name,kwargs in [("balanced",{}),("flexible",{"allow_partial":True}),("strict",{"allow_fallback":True})]:
            with self.assertRaises(ValueError): authorize(name,**kwargs)

    def test_partial_crop_pixels(self):
        j=crop_job()
        out=render_frame(self.image,j,self.balanced,SIZE,OUT)
        self.assertEqual(out.tobytes(),self.image.crop(tuple(j["viewport"])).tobytes())

    def test_strict_rejects_partial(self):
        with self.assertRaises(ValueError): render_frame(self.image,crop_job(),self.strict,SIZE,OUT)

    def test_strict_accepts_contained(self):
        j=crop_job(); j.update(bbox=[60,5,100,90],visibility=1.0)
        self.assertEqual(render_frame(self.image,j,self.strict,SIZE,OUT).size,OUT)

    def test_fallback_retains_foreground(self):
        out=render_frame(self.image,fallback_job(),self.flex,SIZE,OUT)
        fg=self.image.resize((54,32),Image.Resampling.LANCZOS)
        self.assertEqual(out.crop((0,32,54,64)).tobytes(),fg.tobytes())

    def test_fallback_blocked(self):
        with self.assertRaises(ValueError): render_frame(self.image,fallback_job(),self.balanced,SIZE,OUT)

    def test_fallback_no_fake_visibility(self):
        j=fallback_job(); j["visibility"]=1
        with self.assertRaises(ValueError): validate_frame(j,SIZE,self.flex,OUT)

    def test_fallback_not_full_source(self):
        j=fallback_job(); j["viewport"]=[1,0,160,96]
        with self.assertRaises(ValueError): validate_frame(j,SIZE,self.flex,OUT)

    def test_below_threshold(self):
        j=crop_job(); j.update(bbox=[0,0,100,96],visibility=.49)
        with self.assertRaises(ValueError): validate_frame(j,SIZE,self.balanced,OUT)

    def test_tampered_visibility(self):
        j=crop_job(); j["visibility"]=.95
        with self.assertRaises(ValueError): validate_frame(j,SIZE,self.balanced,OUT)

    def test_bad_boxes(self):
        for vp in [[-1,0,53,96],[51,0,106,96],[51.0,0,105,96],[51,0,51,96]]:
            j=crop_job(); j["viewport"]=vp
            with self.subTest(vp=vp), self.assertRaises(ValueError):
                validate_frame(j,SIZE,self.balanced,OUT)

    def test_missing_bbox(self):
        j=crop_job(); j["bbox"]=None
        with self.assertRaises(ValueError): validate_frame(j,SIZE,self.balanced,OUT)

    def test_bad_image(self):
        for image in (Image.new("L",SIZE),Image.new("RGB",(1,1))):
            with self.assertRaises(ValueError): render_frame(image,crop_job(),self.balanced,SIZE,OUT)

    def test_abstain(self):
        j=dict(frame_id=0,scene_id=1,decision="abstain",layout="abstain",bbox=None,viewport=None,visibility=None)
        with self.assertRaises(ValueError): render_frame(self.image,j,self.strict,SIZE,OUT)

def upstream_tests(integration,viewport,trajectory):
    a,b,c=map(load,(integration,viewport,trajectory))
    results=[]
    for p in PRESETS.values():
        for alpha in (.1,.2,.25,.3,.5,1.0):
            plan=build_plan(a,b,c,p,(1920,1140),alpha)
            results.append(dict(policy=p.name,alpha=alpha,counts=plan["decision_counts"],
                                complete_renderable=plan["complete_renderable"]))
    bad=deepcopy(c)
    bad["results"][0]["runs"][0]["frames_detail"][0]["visibility"]=.5
    try: build_plan(a,b,bad,PRESETS["strict"],(1920,1140))
    except ValueError: pass
    else: raise AssertionError("Tampered report accepted")
    return results

def media_smoke():
    with TemporaryDirectory() as td:
        d=Path(td); source=d/"source.mp4"; output=d/"diagnostic.mp4"
        run(["ffmpeg","-nostdin","-v","error","-f","lavfi","-i","testsrc2=size=160x96:rate=30:duration=0.6",
             "-f","lavfi","-i","sine=frequency=440:sample_rate=48000:duration=0.6",
             "-c:v","libx264","-pix_fmt","yuv420p","-c:a","aac","-threads","2",source])
        jobs=[crop_job(i) for i in range(15)]+[fallback_job(i) for i in range(15,18)]
        plan=dict(policy="flexible",threshold=.65,alpha=.1,source_size=list(SIZE),
                  output_size=[1080,1920],frames=jobs,total_frames=18,complete_renderable=True,
                  decision_counts=dict(Counter(j["decision"] for j in jobs)),
                  segments=[],production_execution_authorized=False)
        p=authorize("flexible",allow_partial=True,allow_fallback=True)
        try: execute(source,output,plan,p,"0"*64)
        except ValueError: pass
        else: raise AssertionError("Wrong source hash accepted")
        blocked=dict(plan,complete_renderable=False)
        try: execute(source,output,blocked,p,sha256(source))
        except ValueError: pass
        else: raise AssertionError("Blocked timeline accepted")
        result=execute(source,output,plan,p,sha256(source))
        if not result["diagnostic_execution_passed"] or not result["output_audio_verification"]["audio_preserved"]:
            raise AssertionError("Media smoke test failed")
        return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("integration","viewport","trajectory"): p.add_argument("--"+k)
    p.add_argument("--media-smoke",action="store_true")
    args=p.parse_args()
    r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(FrameTests))
    if not r.wasSuccessful(): return 1
    if any((args.integration,args.viewport,args.trajectory)):
        if not all((args.integration,args.viewport,args.trajectory)): p.error("Provide all three upstream reports")
        results=upstream_tests(args.integration,args.viewport,args.trajectory)
        print("All upstream configurations passed:",len(results))
        print(json.dumps(results,indent=2))
    if args.media_smoke: print(json.dumps(media_smoke(),indent=2))
    return 0

if __name__=="__main__": raise SystemExit(main())
