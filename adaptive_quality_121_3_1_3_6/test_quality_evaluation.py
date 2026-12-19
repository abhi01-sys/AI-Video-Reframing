"""Unit tests, exact snapshot checks, and a synthetic sample-decode smoke test."""
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from PIL import Image
from consolidated_quality_report import (ROOT,evaluate_metadata,select_frames,fidelity,
    media_review,read_inputs)
from subject_visibility_evaluation import summarize
from baseline_adaptive_comparison import baseline_windows
from source_provenance_verification import verify_report_links,verify_media,verify_unchanged
from policy_geometry_validator import authorize
from output_audio_verifier import run,sha256
from layout_transition_evaluation import transitions

class QualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report,cls.plan,cls.rows,cls.views,cls.policy,cls.audit,cls.paths=evaluate_metadata(ROOT/"inputs")
        _,cls.data=read_inputs(ROOT/"inputs")
    def test_coverage(self):
        self.assertEqual(len(self.rows),330)
        self.assertEqual(self.report["subject_visibility"]["fallback_frames"],33)
        self.assertEqual(self.report["subject_visibility"]["missing_geometry_frames"],12)
        self.assertGreaterEqual(self.report["subject_visibility"]["crops"]["min_pct"],65)
    def test_matched(self):
        r=self.report["baseline_comparison"]["matched"]
        self.assertEqual(r["matched_frames"],330)
        self.assertAlmostEqual(r["baseline"]["mean_pct"],71.11100255246741)
        self.assertAlmostEqual(r["adaptive"]["mean_pct"],81.53250274170951)
        self.assertEqual(r["adaptive_better"]+r["baseline_better"]+r["equal"],330)
        self.assertEqual(r["improvement_over_one_pp"]+r["decline_over_one_pp"]+r["within_one_pp"],330)
        self.assertFalse(self.report["baseline_comparison"]["timing_diagnostics"]["speedup_claim_authorized"])
    def test_motion_pairs(self):
        m=self.report["camera_motion"]
        self.assertEqual(m["pair_count"],323); self.assertEqual(m["triple_count"],316)
        for i in m["pair_frame_ids"]:
            self.assertEqual(self.plan["frames"][i]["scene_id"],self.plan["frames"][i-1]["scene_id"])
            self.assertEqual(self.plan["frames"][i-1]["decision"],"crop_candidate")
    def test_transitions(self):
        l=self.report["layout_transitions"]
        self.assertEqual(l["layout_switches"],1)
        self.assertEqual(l["scene_cuts"],6)
        self.assertEqual(l["switches"][0]["frame_after"],33)
        self.assertAlmostEqual(l["switches"][0]["time_seconds"],1.1)
    def test_baseline_index_error(self):
        rows=deepcopy(self.data["baseline_metrics"]); rows[0]["frame"]=0
        with self.assertRaises(ValueError):
            baseline_windows(rows,self.data["baseline_summary"],self.plan["source_size"],363,30)
    def test_baseline_tampered_center(self):
        rows=deepcopy(self.data["baseline_metrics"]); rows[4]["crop_center_x"]+=1
        with self.assertRaises(ValueError):
            baseline_windows(rows,self.data["baseline_summary"],self.plan["source_size"],363,30)
    def test_audit_hash_error(self):
        bad=deepcopy(self.audit); bad["upstream_report_sha256"]["trajectory"]="0"*64
        with self.assertRaises(ValueError):
            verify_report_links(bad,self.data["baseline_summary"],self.paths,self.plan)
    def test_audit_segment_error(self):
        bad=deepcopy(self.audit); bad["segments"][0]["end_frame_exclusive"]+=1
        with self.assertRaises(ValueError):
            verify_report_links(bad,self.data["baseline_summary"],self.paths,self.plan)
    def test_unknown_not_zero(self):
        r=summarize([],10); self.assertIsNone(r["mean_pct"]); self.assertEqual(r["coverage_pct"],0)
    def test_fidelity(self):
        a=Image.new("RGB",(4,4),(0,0,0)); b=Image.new("RGB",(4,4),(10,10,10))
        self.assertAlmostEqual(fidelity(a,b)["rgb_mae"],10)
        self.assertTrue(fidelity(a,a)["pixels_identical"])
    def test_no_overclaim(self):
        for key in ("local_media_evaluation_passed","visual_quality_verified","production_execution_authorized","source_identity_verified"):
            self.assertFalse(self.report[key])
    def test_media_review_smoke(self):
        with TemporaryDirectory() as td:
            d=Path(td); s=d/"source.mp4"; a=d/"adaptive.mp4"; b=d/"baseline.mp4"
            run(["ffmpeg","-nostdin","-v","error","-f","lavfi","-i","testsrc2=size=160x96:rate=30:duration=0.2","-f","lavfi","-i","sine=frequency=440:sample_rate=48000:duration=0.2","-c:v","libx264","-c:a","aac","-pix_fmt","yuv420p",s])
            run(["ffmpeg","-nostdin","-v","error","-i",s,"-vf","crop=54:96:51:0,scale=90:160","-c:v","libx264","-c:a","copy","-pix_fmt","yuv420p",a])
            b.write_bytes(a.read_bytes())
            f=[dict(frame_id=i,scene_id=1,decision="crop_candidate",layout="single_subject",
                    background_effect="none",bbox=[48,0,108,96],viewport=[51,0,105,96],visibility=.9) for i in range(6)]
            p=dict(source_size=[160,96],output_size=[90,160],frames=f,total_frames=6)
            links=dict(reported_source_sha256=sha256(s),expected_adaptive_output_sha256=sha256(a))
            audit=dict(output_audio_verification=dict(fps=30))
            verified=verify_media(s,a,b,p,audit,links)
            self.assertTrue(verified["adaptive_audio_payload_timing_verified"])
            verify_unchanged(s,a,b,verified)
            with self.assertRaises(ValueError):
                verify_media(s,a,b,p,audit,dict(links,expected_adaptive_output_sha256="0"*64))
            ids=[0,2,5]
            self.assertEqual(list(select_frames(s,ids,(160,96))),ids)
            review=media_review(s,a,b,p,{i:(51,0,105,96) for i in ids},
                    authorize("flexible",allow_partial=True,allow_fallback=True),ids,d/"review.jpg")
            self.assertEqual(review["sample_count"],3)
            self.assertTrue((d/"review.jpg").is_file())
            self.assertFalse(review["visual_quality_verified"])
if __name__=="__main__": unittest.main(verbosity=2)
