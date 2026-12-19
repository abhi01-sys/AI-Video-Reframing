"""Crop-first regression tests: geometry, visual target scoring contract, and MP4."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,sleep
from unittest import TestCase,main
from unittest.mock import patch
from fastapi.testclient import TestClient
from . import app as web
from .backend import integrated_pipeline as pipeline
from .backend import semantic_selection as semantic
from .backend.advanced_layouts import build_plan,validate_any_plan
from .backend.instruction_parser import parse_instruction
from .backend.tracking_cache import save_new,video_description
from .test_semantic import make_video

PROMPT='Track the person described as "a man wearing a dark brown overcoat, beige suit, gold-framed sunglasses and patterned tie" in 9:16 with crop-first tracking and responsive camera movement and flexible coverage and crop only.'
TARGET=parse_instruction(PROMPT)["config"]["target"]

def geometry_cache():
    frames=[]
    for i in range(30):
        # subject moves right, with one wide box, an interior gap and an edge gap.
        x=10+i*3; b=[x,10,x+30,90]
        if i==20:b=[30,8,150,90]
        ds=[] if i in (0,5,6,29) else [{"track_id":1,"bbox":b,"confidence":.9}]
        frames.append(dict(frame_id=i,scene_id=1,detections=ds))
    return dict(width=160,height=96,fps="30",total_frames=30,frames=frames)

def plan(cache,threshold=.65):
    return build_plan(cache,threshold,.35,1,threshold<1,False,"crop_first",None,(1080,1920))

def fixture(source,cache_dir,model):
    info=video_description(source)
    ds=[{"track_id":1,"bbox":[10,8,55,90],"confidence":.95},
        {"track_id":2,"bbox":[100,8,145,90],"confidence":.98}]
    cache=dict(schema="reframe-tracks-v1",**info,detector={"name":"synthetic_person_tracks"},frames=[
        {"frame_id":i,"scene_id":1,"detections":[d for d in ds if d["track_id"]!=1 or i not in (0,5,6,17)]}
        for i in range(info["total_frames"])])
    path=Path(cache_dir)/"crop_fixture.json";save_new(path,cache)
    return cache,path,False

class CropFirstTests(TestCase):
    def test_true_crop_and_bounded_recovery(self):
        cache=geometry_cache();p=plan(cache)
        self.assertEqual(validate_any_plan(cache,p),{"single_subject":30})
        s=p["crop_tracking_summary"]
        self.assertEqual((s["detected_frames"],s["interpolated_frames"],s["edge_hold_frames"],s["detected_below_requested_coverage"]),(26,2,2,1))
        self.assertIsNone(p["frames"][5]["bbox"])
        self.assertIsNone(p["frames"][5]["visibility"])
        self.assertEqual(p["frames"][5]["estimated_bbox"],[25,10,55,90])
        self.assertGreater(p["frames"][28]["viewport"][0],p["frames"][1]["viewport"][0])
        # Narrow crop must maximize actual visible area rather than misreport 65%.
        self.assertAlmostEqual(p["frames"][20]["visibility"],54/120)
        broken=deepcopy(p);broken["frames"][5]["visibility"]=1.0
        with self.assertRaises(ValueError):validate_any_plan(cache,broken)
        broken=deepcopy(p);broken["frames"][20]["viewport"]=[0,0,160,96]
        with self.assertRaises(ValueError):validate_any_plan(cache,broken)
    def test_long_gap_and_cut_fail(self):
        cache=geometry_cache()
        for r in cache["frames"][4:22]:r["detections"]=[]
        with self.assertRaisesRegex(ValueError,"missing for 19|missing for 18"):plan(cache)
        cache=geometry_cache()
        # New scene has no observations and must not borrow from scene 1.
        for r in cache["frames"][28:]:
            r["scene_id"]=2;r["detections"]=[]
        with self.assertRaisesRegex(ValueError,"Scene 2"):plan(cache)
        with self.assertRaises(ValueError):plan(geometry_cache(),1)
    def test_parser_and_scoring_contract(self):
        cfg=parse_instruction(PROMPT)["config"]
        self.assertEqual(cfg["layout"],"crop_first");self.assertEqual(cfg["min_run"],1)
        self.assertFalse(cfg["fallback"]);self.assertTrue(semantic.needs_clip(TARGET))
        self.assertIn("gold-framed sunglasses",semantic.clip_labels(TARGET)[0])
        for extra in [" and allow blurred fit fallback"," and minimum crop interval 15 frames"," and group crop"]:
            with self.assertRaises(ValueError):parse_instruction(PROMPT.rstrip(".")+extra)
        with self.assertRaises(ValueError):parse_instruction('Track the person described as "short" in 9:16')
    def test_web_job_real_encoding_mocked_tracking_and_clip(self):
        with TemporaryDirectory() as d,TestClient(web.app,base_url="http://127.0.0.1") as c:
            root=Path(d);src=root/"colors.mp4";make_video(src)
            model=root/"fake.pt";model.write_bytes(b"fixture");clip=root/"clip";clip.mkdir()
            data={"input_mode":"instruction","instruction":PROMPT,"target":TARGET,
                  "layout":"crop_first","alpha":"0.35","min_run":"1"}
            with patch.object(web,"MODEL",model),patch.object(web,"CLIP_MODEL",None):
                r=c.post("/api/jobs",files={"video":("colors.mp4",src.read_bytes(),"video/mp4")},data=data)
                self.assertEqual(r.status_code,503,r.text)
            # Mock only model inference, retain actual sampled image decoding and
            # semantic aggregation. Red crop gets high synthetic appearance score.
            def scorer(crop):
                r,g,b=crop.resize((1,1)).getpixel((0,0))
                return .95 if r>b else .10
            with patch.object(web,"MODEL",model),patch.object(web,"CLIP_MODEL",clip),patch.object(pipeline,"get_cache",side_effect=fixture),patch.object(semantic,"LocalCLIP",return_value=scorer):
                r=c.post("/api/jobs",files={"video":("colors.mp4",src.read_bytes(),"video/mp4")},data=data)
                self.assertEqual(r.status_code,202,r.text)
                url="/api/jobs/"+r.json()["job_id"];deadline=monotonic()+60
                while monotonic()<deadline:
                    j=c.get(url).json()
                    if j["state"] in ("completed","failed"):break
                    sleep(.1)
                self.assertEqual(j["state"],"completed",j)
                result=j["result"]
                self.assertEqual(result["selected_tracks"],{"1":1})
                self.assertEqual(result["semantic_selection"]["method"],"local_clip_description")
                self.assertEqual(result["layout_counts"],{"single_subject":18})
                self.assertEqual(result["crop_tracking_summary"]["detected_frames"],14)
                self.assertEqual(result["crop_tracking_summary"]["interpolated_frames"],2)
                self.assertEqual(result["crop_tracking_summary"]["edge_hold_frames"],2)
                self.assertTrue(result["media_verification"]["audio_preserved"])
                self.assertTrue(result["media_verification"]["output_video_verified"])
                self.assertEqual(c.delete(url).status_code,200)

if __name__=="__main__":main(verbosity=2)
