"""Geometry, tampering, actual image and media integration for Phase 128."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,main
from unittest.mock import patch
from PIL import Image,ImageDraw
from .backend import integrated_pipeline as pipeline
from .backend.advanced_layouts import build_plan,validate_any_plan,panel_sizes
from .backend.rendering import image_render
from .backend.background_effects import foreground_blur
from .backend.instruction_parser import parse_instruction
from .test_semantic import fixture,make_video

def plan_for(cache,comp,size=(640,360),effect="none",fallback=False):
    return build_plan(cache,.65,.1,1,True,fallback,"mixed",None,size,comp,effect)

def simple_cache():
    rows=[{"frame_id":i,"scene_id":1,"detections":[{"track_id":1,"bbox":[10,8,55,90],"confidence":.95},
        {"track_id":2,"bbox":[100,8,145,90],"confidence":.98}]} for i in range(4)]
    return {"width":160,"height":96,"total_frames":len(rows),"frames":rows}

class AdvancedTests(TestCase):
    def test_intents_and_conflicts(self):
        self.assertEqual(parse_instruction("9:16 with split-screen layout")["config"]["composition"],"split")
        self.assertEqual(parse_instruction("1:1 with fit full source with black bars")["config"]["composition"],"fit_black")
        self.assertEqual(parse_instruction("9:16 with blur background using SAM")["config"]["effect"],"sam_blur")
        for s in ["track the person wearing a red shirt and split-screen","group crop with blur background using SAM and allow blurred fit fallback",
                  "fit with blur and no background effect","crop only and fit with black bars","fit with blur and allow blurred fit fallback"]:
            with self.subTest(s=s),self.assertRaises(ValueError):parse_instruction(s)

    def test_group_split_fit_and_tampering(self):
        c=simple_cache()
        g=plan_for(c,"group");self.assertEqual(validate_any_plan(c,g),{"group_crop":4})
        s=plan_for(c,"split",(1080,1350));self.assertEqual(validate_any_plan(c,s),{"split_screen":4})
        self.assertEqual(panel_sizes((1080,1350)),[(1080,675),(1080,675)])
        for corrupted in ("tile","subject"):
            bad=deepcopy(s)
            if corrupted=="tile":bad["frames"][0]["tiles"][0]["size"]=[100,100]
            else:bad["frames"][0]["subject_boxes"][0]=[0,0,10,10]
            with self.assertRaises(ValueError):validate_any_plan(c,bad)
        impossible=plan_for(c,"group",(1080,1920));self.assertEqual(validate_any_plan(c,impossible),{"abstain":4})
        allowed=plan_for(c,"group",(1080,1920),fallback=True);self.assertEqual(validate_any_plan(c,allowed),{"fit_with_blur":4})
        f=plan_for(c,"fit_black",(640,480));self.assertEqual(validate_any_plan(c,f),{"fit_with_black":4})

    def test_image_render_and_mask(self):
        c=simple_cache();im=Image.new("RGB",(160,96),"red")
        ImageDraw.Draw(im).rectangle((90,0,159,95),fill="blue")
        for comp,size in [("group",(640,360)),("split",(360,640)),("fit_black",(640,480)),("fit_blur",(360,640))]:
            p=plan_for(c,comp,size);out=image_render(im,p["frames"][0],size)
            self.assertEqual(out.size,size)
            if comp=="split":
                self.assertEqual(out.getpixel((180,160)),(255,0,0))
                self.assertEqual(out.getpixel((180,480)),(0,0,255))
        mask=Image.new("L",im.size,0);ImageDraw.Draw(mask).rectangle((10,8,54,89),fill=255)
        mocked=foreground_blur(im,[[10,8,55,90]],"sam_blur",lambda *_:mask)
        self.assertEqual(mocked.size,im.size);self.assertEqual(mocked.getpixel((30,40)),(255,0,0))
        with self.assertRaises(ValueError):foreground_blur(im,[[10,8,55,90]],"sam_blur",lambda *_:Image.new("L",im.size))

    def test_encoded_layouts(self):
        with TemporaryDirectory() as d:
            root=Path(d);src=root/"source.mp4";make_video(src)
            model=root/"mock.pt";model.write_bytes(b"fixture")
            for k,(comp,size,effect) in enumerate([("group",(640,360),"none"),("split",(360,640),"none"),
                    ("fit_black",(640,480),"none"),("fit_blur",(360,640),"none"),("single",(640,480),"box_blur")]):
                with self.subTest(comp=comp,effect=effect):
                    with patch.object(pipeline,"get_cache",side_effect=fixture):
                        r=pipeline.run_pipeline(src,root/f"cache{k}",model,root/f"out{k}",.65,.1,1,True,False,"mixed",
                                                 output_size=size,composition=comp,effect=effect)
                    self.assertEqual(r["stage"],"diagnostic_completed",r)
                    v=r["render"]["media_verification"]
                    self.assertEqual((v["width"],v["height"]),size)
                    self.assertTrue(v["audio_preserved"])

if __name__=="__main__":main(verbosity=2)
