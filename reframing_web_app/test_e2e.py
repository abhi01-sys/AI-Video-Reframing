"""Phase 129: upload-to-download matrix; actual encoding, fixture tracks."""
from unittest import TestCase,main
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,sleep
from hashlib import sha256
from fastapi.testclient import TestClient
from . import app as web
from .backend import integrated_pipeline as pipeline
from .test_semantic import make_video,fixture
from .backend.media import run,inspect_video

def wait(c,url,timeout=60):
    end=monotonic()+timeout
    while monotonic()<end:
        r=c.get(url)
        if r.status_code!=200:raise AssertionError(r.text)
        j=r.json()
        if j["state"] in ("completed","failed"):return j
        sleep(.1)
    raise AssertionError("Job did not reach terminal state")

def form_from_preview(c,prompt):
    r=c.post("/api/instructions/parse",json={"instruction":prompt})
    if r.status_code!=200:raise AssertionError(r.text)
    cfg=r.json()["config"]
    return {"input_mode":"instruction","instruction":prompt,"output_width":cfg["output_size"][0],
            "output_height":cfg["output_size"][1],"threshold":cfg["threshold"],"alpha":cfg["alpha"],
            "min_run":cfg["min_run"],"fallback":str(cfg["fallback"]).lower(),"layout":cfg["layout"],
            "normalize_input":str(cfg["normalize"]).lower(),"target":cfg["target"],
            "composition":cfg["composition"],"effect":cfg["effect"]}

class E2ETests(TestCase):
    def test_uploaded_prompt_matrix(self):
        with TestClient(web.app,base_url='http://127.0.0.1') as c,TemporaryDirectory() as d:
            root=Path(d);src=root/"source.mp4";make_video(src)
            original=src.read_bytes();model=root/"fixture.pt";model.write_bytes(b"fixture")
            cases=[
                ("640x360 with group crop","group_crop",(640,360)),
                ("360x640 with split-screen layout","split_screen",(360,640)),
                ("640x480 with fit full source with black bars","fit_with_black",(640,480)),
                ("360x640 with fit full source with blur","fit_with_blur",(360,640)),
                ("Track the person wearing a red shirt in 640x480 with blur background using a box mask","single_subject",(640,480)),
            ]
            with patch.object(web,"MODEL",model),patch.object(pipeline,"get_cache",side_effect=fixture):
                for prompt,layout,size in cases:
                    with self.subTest(layout=layout):
                        data=form_from_preview(c,prompt)
                        r=c.post("/api/jobs",files={"video":("source.mp4",original,"video/mp4")},data=data)
                        self.assertEqual(r.status_code,202,r.text)
                        token=r.json()["job_id"];url="/api/jobs/"+token
                        j=wait(c,url);self.assertEqual(j["state"],"completed",j)
                        report=c.get(url+"/report").json()
                        self.assertEqual(report["layout_counts"],{layout:18})
                        self.assertEqual(report["source_sha256"],sha256(original).hexdigest())
                        v=report["media_verification"]
                        self.assertEqual((v["width"],v["height"]),size);self.assertEqual(v["frames_verified"],18)
                        self.assertTrue(v["audio_preserved"])
                        downloaded=c.get(url+"/video?download=true")
                        self.assertEqual(downloaded.status_code,200)
                        self.assertEqual(sha256(downloaded.content).hexdigest(),v["output_sha256"])
                        dest=root/"download.mp4";dest.write_bytes(downloaded.content)
                        self.assertEqual(inspect_video(dest)["frames"],18)
                        self.assertFalse((web.BASE/token/"source.mp4").exists())
                        self.assertEqual(c.delete(url).status_code,200);self.assertEqual(c.get(url).status_code,404)
                        self.assertFalse((web.BASE/token).exists())
                self.assertEqual(src.read_bytes(),original)

    def test_fail_closed_and_no_audio(self):
        with TestClient(web.app,base_url='http://127.0.0.1') as c,TemporaryDirectory() as d:
            root=Path(d);src=root/"silent.mp4";model=root/"fake.pt";model.write_bytes(b"fixture")
            run(["ffmpeg","-nostdin","-v","error","-f","lavfi","-i","color=black:size=160x96:rate=30:duration=0.6",
                 "-c:v","libx264","-pix_fmt","yuv420p",src])
            with patch.object(web,"MODEL",model),patch.object(pipeline,"get_cache",side_effect=fixture):
                for prompt,expected in [("9:16 with group crop","failed"),("Track the person wearing a red shirt in 1:1","failed"),
                                        ("640x480 with fit full source with black bars","completed")]:
                    with self.subTest(prompt=prompt):
                        r=c.post("/api/jobs",files={"video":("silent.mp4",src.read_bytes(),"video/mp4")},data=form_from_preview(c,prompt))
                        self.assertEqual(r.status_code,202,r.text)
                        url="/api/jobs/"+r.json()["job_id"];j=wait(c,url)
                        self.assertEqual(j["state"],expected,j)
                        if expected=="failed":self.assertEqual(c.get(url+"/video").status_code,409)
                        else:self.assertEqual(j["result"]["media_verification"]["audio_status"],"no_source_audio")
                        self.assertEqual(c.delete(url).status_code,200)

    def test_invalid_media_and_model_gating(self):
        with TestClient(web.app,base_url='http://127.0.0.1') as c,TemporaryDirectory() as d:
            model=Path(d)/"fake.pt";model.write_bytes(b"fixture")
            with patch.object(web,"MODEL",model),patch.object(web,"CLIP_MODEL",None),patch.object(web,"SAM_MODEL",None):
                for p in ["Track the person holding a mobile phone in 1:1","9:16 with blur background using SAM"]:
                    r=c.post("/api/jobs",files={"video":("a.mp4",b"x")},data=form_from_preview(c,p))
                    self.assertEqual(r.status_code,503,r.text)
                self.assertFalse(c.get("/api/health").json()["busy"])
                r=c.post("/api/jobs",files={"video":("bad.mp4",b"not valid media")})
                self.assertEqual(r.status_code,202,r.text)
                url="/api/jobs/"+r.json()["job_id"];j=wait(c,url);self.assertEqual(j["state"],"failed")
                self.assertEqual(c.get(url+"/video").status_code,409)
                self.assertEqual(c.delete(url).status_code,200)

if __name__=="__main__":main(verbosity=2)
