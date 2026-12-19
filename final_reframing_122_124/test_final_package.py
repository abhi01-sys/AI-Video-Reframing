"""Offline unit and media smoke tests; no model downloads; no real-video research claims."""
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from fractions import Fraction
from .phase_123.tracking_cache import validate_cache,video_description,save_new,reference_boxes
from .phase_123.planning import adaptive_plan,baseline_plan,validate_plan,constrained_view
from .phase_123.policy_geometry_validator import visibility
from .phase_123.media import run,sha256
from .phase_123.legacy_metadata_adapter import convert
from .phase_123.integrated_pipeline import run_pipeline
from .phase_122.benchmark import execute,evaluate_clip
from .phase_122.metrics import compare,metrics
from .phase_124.research_bundle import generate

ROOT=Path(__file__).resolve().parent

def cache_fixture(info=None,missing=True):
    info=info or dict(source_sha256="1"*64,width=160,height=96,fps="30",total_frames=18)
    rows=[]
    for i in range(info["total_frames"]):
        d=[] if missing and i<3 else [dict(track_id=1,bbox=[45+i%12,12,85+i%12,86],confidence=.9)]
        rows.append(dict(frame_id=i,scene_id=1,detections=d))
    return dict(schema="reframe-tracks-v1",**info,detector=dict(name="synthetic_fixture"),frames=rows)

class Tests(unittest.TestCase):
    def test_hash_validation(self):
        c=cache_fixture()
        with self.assertRaises(ValueError):validate_cache(c,dict(source_sha256="0"*64))
    def test_cache_duplicate_track(self):
        c=cache_fixture();c["frames"][4]["detections"]*=2
        with self.assertRaises(ValueError):validate_cache(c,{k:c[k] for k in ("source_sha256","width","height","fps","total_frames")})
    def test_constrained_crop(self):
        v,_=constrained_view([0,0,130,95],54,96,160,96,.4,(100,0),.1)
        self.assertGreaterEqual(visibility([0,0,130,95],v),Fraction(2,5))
    def test_mixed_vs_hold(self):
        c=cache_fixture();mixed=adaptive_plan(c,layout_policy="mixed");hold=adaptive_plan(c,layout_policy="scene_hold")
        self.assertEqual(validate_plan(c,mixed),{"fit_with_blur":3,"single_subject":15})
        self.assertEqual(validate_plan(c,hold),{"fit_with_blur":18})
        self.assertEqual(hold["frames"][3]["reason"],"scene_hold_transition_guard")
    def test_strict_blocks(self):
        c=cache_fixture()
        p=adaptive_plan(c,threshold=1,allow_partial=False,allow_fallback=False,layout_policy="mixed")
        self.assertEqual(validate_plan(c,p)["abstain"],3)
    def test_permission(self):
        with self.assertRaises(ValueError):adaptive_plan(cache_fixture(),threshold=.65,allow_partial=False)
    def test_override(self):
        with self.assertRaises(ValueError):adaptive_plan(cache_fixture(),overrides={"1":9})
    def test_reference_hash(self):
        with self.assertRaises(ValueError):
            reference_boxes(cache_fixture(),dict(schema="reframe-reference-v1",source_sha256="incorrect",frames=[]))
    def test_pairing(self):
        c=cache_fixture();refs,_=reference_boxes(c);base=metrics(c,baseline_plan(c),refs)
        m=metrics(c,adaptive_plan(c,layout_policy="mixed"),refs)
        p=compare(base,m)
        self.assertEqual(p["common_reference_frames"],15)
        self.assertEqual(p["common_crop_reference_frames"],15)
        self.assertEqual(p["common_crop_motion_pairs"],14)
        self.assertEqual(p["common_acceleration_triples"],13)
    def test_ablation(self):
        c=cache_fixture();refs,_=reference_boxes(c);plans,variants,ablation,_=evaluate_clip(c,refs)
        self.assertEqual(len(variants),7)
        self.assertEqual(variants["flex_scene_hold"]["metrics"]["within_scene_layout_switches"],0)
        self.assertEqual(variants["flex_mixed"]["metrics"]["within_scene_layout_switches"],1)
        self.assertEqual(ablation["common_reference_frames"],15)
    def test_legacy_metadata(self):
        import json
        m=json.loads((ROOT/"phase_123/examples/legacy_test2_metadata.json").read_text(encoding="utf-8-sig"))
        p=dict(source_sha256="1"*64,width=1920,height=1140,fps="30",total_frames=363)
        c,o=convert(m,p,"0"*64)
        self.assertEqual(len(c["frames"]),363);self.assertEqual(len(o["scene_tracks"]),7)
        self.assertFalse(c["detector"]["original_source_hash_embedded"])
    def test_media_benchmark_integration_documentation(self):
        with TemporaryDirectory() as tmp:
            d=Path(tmp);cd=d/"cache";videos=[]
            for j,pattern in enumerate(("testsrc2","smptebars")):
                s=d/f"clip{j}.mp4"
                run(["ffmpeg","-nostdin","-v","error","-f","lavfi","-i",f"{pattern}=size=160x96:rate=30:duration=0.6",
                     "-f","lavfi","-i","sine=frequency=440:sample_rate=48000:duration=0.6",
                     "-c:v","libx264","-pix_fmt","yuv420p","-c:a","aac","-threads","2",s])
                info=video_description(s);cache=cache_fixture(info,missing=(j==0))
                save_new(cd/f"{info['source_sha256']}.json",cache);videos.append(s)
            report=execute(videos,d/"nonexistent-model.pt",cd,d/"benchmark",render=False)
            self.assertTrue(report["multi_video_geometry_evaluation_passed"])
            self.assertEqual(report["completed_clips"],2)
            integration=run_pipeline(videos[0],cd,d/"nonexistent-model.pt",d/"integration",
                                     .65,.1,15,True,True,"mixed")
            self.assertEqual(integration["stage"],"diagnostic_completed",integration)
            self.assertTrue(integration["render"]["media_verification"]["audio_preserved"])
            self.assertTrue(integration["tracking_cache_reused"])
            # Never publish synthetic results as research.
            with self.assertRaises(ValueError):generate(d/"benchmark/multi_video_report.json",d/"integration/integration_report.json",d/"draft")
            # A no-result draft must remain honest about absent data.
            blank=dict(report,attempted_clips=0,completed_clips=0,videos=[],aggregate=[],
                       multi_video_geometry_evaluation_passed=False,all_attempted_completed=False)
            save_new(d/"empty.json",blank)
            generate(d/"empty.json",d/"integration/integration_report.json",d/"empty_draft")
            self.assertTrue((d/"empty_draft/research_draft.md").is_file())
            self.assertIn("Incomplete multi-video evaluation",(d/"empty_draft/research_draft.md").read_text())

if __name__=="__main__":unittest.main(verbosity=2)
