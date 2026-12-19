"""Independent tests of exact geometry, policies and dynamic image rendering."""
from copy import deepcopy
from unittest import TestCase,main
from PIL import Image
from .backend.formats import PRESETS,crop_size,validate_output_size
from .backend.planning import adaptive_plan,validate_plan
from .backend.rendering import image_render

def cache(w=320,h=192,bbox=None):
    b=bbox or [w//3,h//5,2*w//3,4*h//5]
    rows=[{"frame_id":i,"scene_id":1,"detections":[{"track_id":1,"bbox":b,"confidence":.9}]} for i in range(4)]
    return {"width":w,"height":h,"total_frames":len(rows),"frames":rows}

class FormatTests(TestCase):
    def test_dimensions(self):
        for size in list(PRESETS.values())+[(640,480),(64,1920)]:
            self.assertEqual(validate_output_size(size),size)
        for size in [(1920,1920),(0,720),(65,72),(1922,720),(640.0,480),(True,720)]:
            with self.subTest(size=size),self.assertRaises(ValueError):
                validate_output_size(size)

    def test_exact_crop_on_mixed_sources(self):
        for w,h in [(1920,1140),(1080,1920),(641,481),(1024,1024)]:
            for ow,oh in list(PRESETS.values())+[(640,480)]:
                with self.subTest(source=(w,h),output=(ow,oh)):
                    cw,ch=crop_size(w,h,(ow,oh))
                    self.assertLessEqual(cw,w);self.assertLessEqual(ch,h)
                    self.assertEqual(cw*oh,ch*ow)
                    # A small central subject is fully visible in all these formats.
                    c=cache(w,h,[w//2-10,h//2-10,w//2+10,h//2+10])
                    p=adaptive_plan(c,1,.1,1,False,False,"mixed",output_size=(ow,oh))
                    self.assertEqual(validate_plan(c,p),{"single_subject":4})
                    vp=p["frames"][0]["viewport"]
                    self.assertEqual((vp[2]-vp[0],vp[3]-vp[1]),(cw,ch))

    def test_unavailable_exact_crop(self):
        c=cache()
        self.assertIsNone(crop_size(320,192,(1918,1080)))
        p=adaptive_plan(c,.65,.1,1,True,True,"mixed",output_size=(1918,1080))
        self.assertEqual(validate_plan(c,p),{"fit_with_blur":4})
        self.assertEqual(p["frames"][0]["reason"],"exact_crop_unavailable")
        p=adaptive_plan(c,.65,.1,1,True,False,"mixed",output_size=(1918,1080))
        self.assertEqual(validate_plan(c,p),{"abstain":4})
    
    def test_tampering_rejected(self):
        c=cache()
        p=adaptive_plan(c,.65,.1,1,True,True,"mixed",output_size=(1080,1080))
        bad=deepcopy(p);bad["output_size"]=[1920,1080]
        with self.assertRaises(ValueError):validate_plan(c,bad)
        bad=deepcopy(p);bad["frames"][0]["viewport"][2]-=2
        with self.assertRaises(ValueError):validate_plan(c,bad)

    def test_render_crop_and_fit(self):
        im=Image.new("RGB",(320,192),(200,30,40))
        fit={"layout":"fit_with_blur","viewport":[0,0,320,192]}
        for size in list(PRESETS.values())+[(640,480)]:
            cw,ch=crop_size(*im.size,size)
            crop={"layout":"single_subject","viewport":[0,0,cw,ch]}
            for job in [crop,fit]:
                self.assertEqual(image_render(im,job,size).size,size)

if __name__=="__main__":main(verbosity=2)
