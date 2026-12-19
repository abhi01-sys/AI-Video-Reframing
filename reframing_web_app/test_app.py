"""Tests for HTTP workflow using synthetic source/cached tracks; no model download."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,sleep
from unittest import TestCase,main
from unittest.mock import patch
import hashlib
from fastapi.testclient import TestClient
from . import app as web
from .backend import integrated_pipeline as pipeline
from .backend.tracking_cache import video_description,save_new
from .backend.media import run,inspect_video
from .backend.formats import PRESETS
from .backend.instruction_parser import parse_instruction

class AppTests(TestCase):
    def test_http_and_inputs(self):
        with TestClient(web.app,base_url='http://127.0.0.1') as c, TemporaryDirectory() as d:
            model=Path(d)/"mock.pt";model.write_bytes(b"test")
            with patch.object(web,"MODEL",model):
                self.assertEqual(c.get("/").status_code,200)
                self.assertIn("Reframe Studio",c.get("/").text)
                self.assertEqual(c.get("/static/app.js").status_code,200)
                self.assertTrue(c.get("/api/health").json()["model_ready"])
                self.assertEqual(c.get("/api/jobs/no-such-token").status_code,404)
                self.assertEqual(c.post("/api/jobs",headers={"origin":"https://untrusted.example"},files={"video":("test.mp4",b"x")}).status_code,403)
                self.assertEqual(c.post("/api/jobs",files={"video":("bad.txt",b"x")}).status_code,400)
                self.assertEqual(c.post("/api/jobs",files={"video":("test.mp4",b"x")},data={"threshold":"0.12"}).status_code,422)
                for w,h in [(1079,1920),(1920,1920),(0,1080),(2000,1000),("bad",720)]:
                    self.assertEqual(c.post("/api/jobs",files={"video":("test.mp4",b"x")},data={"output_width":w,"output_height":h}).status_code,422)
                self.assertEqual(c.get("/api/health").json()["output_presets"]["1:1"],[1080,1080])
                self.assertEqual(c.post("/api/jobs",files={"video":("test.mp4",b"x")},data={"layout":"scene_hold"}).status_code,422)
                self.assertEqual(c.post("/api/jobs",files={"video":("test.mp4",b"")}).status_code,400)
    
    def test_full_synthetic_job(self):
        with TestClient(web.app,base_url='http://127.0.0.1') as c,TemporaryDirectory() as d:
            root=Path(d); model=root/"mock.pt";model.write_bytes(b"test");source=root/"synthetic.mp4"
            run(["ffmpeg","-nostdin","-v","error","-f","lavfi","-i","testsrc2=size=160x96:rate=30:duration=0.6",
                "-f","lavfi","-i","sine=frequency=440:sample_rate=48000:duration=0.6",
                "-c:v","libx264","-pix_fmt","yuv420p","-c:a","aac","-threads","2",source])
            normalized=web.normalize(source,root/"normalized.mp4")
            self.assertEqual(inspect_video(normalized)["frames"],18)
            def fixture_cache(src,cache_dir,model_path):
                info=video_description(src);rows=[]
                for i in range(info["total_frames"]):
                    ds=[] if i<3 else [{"track_id":1,"bbox":[45,12,85,86],"confidence":.9}]
                    rows.append({"frame_id":i,"scene_id":1,"detections":ds})
                cache=dict(schema="reframe-tracks-v1",**info,detector={"name":"synthetic_fixture"},frames=rows)
                path=Path(cache_dir)/(info["source_sha256"]+".json");save_new(path,cache)
                return cache,path,True
            with patch.object(web,"MODEL",model),patch.object(pipeline,"get_cache",side_effect=fixture_cache):
                for label,(w,h) in {**PRESETS,"custom":(640,480)}.items():
                    with self.subTest(format=label):
                        params={"threshold":".65","alpha":".1","min_run":"15","fallback":"true","layout":"mixed","output_width":w,"output_height":h}
                        # Keep a regression test for manual mode and run all other formats through instruction mode.
                        prompt=None if label=="9:16" else f"Convert the video to {w}x{h} with smooth camera movement and allow blurred fit fallback"
                        if prompt:params.update(input_mode="instruction",instruction=prompt)
                        r=c.post("/api/jobs",files={"video":("synthetic.mp4",source.read_bytes(),"video/mp4")},data=params)
                        self.assertEqual(r.status_code,202,r.text)
                        job=r.json()["job_id"];url="/api/jobs/"+job
                        deadline=monotonic()+60
                        while monotonic()<deadline:
                            status=c.get(url).json()
                            if status["state"] in ("completed","failed"):break
                            sleep(.15)
                        self.assertEqual(status["state"],"completed",status)
                        v=status["result"]["media_verification"]
                        self.assertEqual(v["frames_verified"],18)
                        self.assertEqual((v["width"],v["height"]),(w,h))
                        self.assertEqual(status["output_size"],[w,h])
                        self.assertTrue(v["audio_preserved"])
                        self.assertEqual(status["result"]["layout_counts"],{"fit_with_blur":3,"single_subject":15})
                        video=c.get(url+"/video?download=true")
                        self.assertEqual(video.status_code,200)
                        self.assertIn(f"reframed_{w}x{h}.mp4",video.headers["content-disposition"])
                        report=c.get(url+"/report").json()
                        self.assertEqual(report["config"]["output_size"],[w,h])
                        review=report["instruction_review"]
                        self.assertEqual(review["input_mode"],"instruction" if prompt else "manual")
                        if prompt:
                            self.assertEqual(review["instruction_sha256"],parse_instruction(prompt)["instruction_sha256"])
                            self.assertNotIn("instruction",review)
                            self.assertEqual(report["config"],parse_instruction(prompt)["config"])
                        self.assertEqual(hashlib.sha256(video.content).hexdigest(),v["output_sha256"])
                        self.assertEqual(c.get(url+"/report").json()["source_sha256"],hashlib.sha256(source.read_bytes()).hexdigest())
                        self.assertEqual(c.delete(url).status_code,200)
                        self.assertEqual(c.get(url).status_code,404)

if __name__=="__main__":main(verbosity=2)
