"""Phase 130: real HTTP boundary, model bypass and ephemeral cache policy."""
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase,main
from unittest.mock import patch
from time import time
import os
from fastapi.testclient import TestClient
from . import app as web
from .backend import integrated_pipeline as pipeline,tracking_cache
from .backend.cache_retention import prune_tracking_cache,CACHE_TTL_SECONDS,MAX_CACHE_FILES
from .test_semantic import make_video,fixture
from .test_e2e import form_from_preview,wait

class HardeningTests(TestCase):
    def client(self):return TestClient(web.app,base_url="http://127.0.0.1")

    def test_local_host_headers_and_origin(self):
        with self.client() as c:
            r=c.get("/")
            self.assertEqual(r.status_code,200)
            self.assertIn("frame-ancestors 'none'",r.headers["content-security-policy"])
            self.assertEqual(r.headers["x-frame-options"],"DENY")
            self.assertEqual(r.headers["cache-control"],"no-store")
            self.assertEqual(c.get("/",headers={"host":"evil.example"}).status_code,400)
            self.assertEqual(c.post("/api/instructions/parse",headers={"origin":"https://evil.example"},json={"instruction":"1:1"}).status_code,403)
            self.assertEqual(c.get("/openapi.json").status_code,404)

    def test_admission_and_streamed_limit(self):
        with self.client() as c:
            with patch.object(web,"BUSY",True):
                self.assertEqual(c.post("/api/jobs",files={"video":("a.mp4",b"x")}).status_code,409)
            with patch.object(web,"MAX_BYTES",128):
                huge=b"x"*(1024*1024+512)
                self.assertEqual(c.post("/api/jobs",files={"video":("a.mp4",huge)}).status_code,413)
                def chunks():
                    yield b'--testboundary\r\nContent-Disposition: form-data; name="video"; filename="x.mp4"\r\nContent-Type: video/mp4\r\n\r\n'
                    for _ in range(20):yield b"x"*65536
                    yield b"\r\n--testboundary--\r\n"
                r=c.post("/api/jobs",headers={"Content-Type":"multipart/form-data; boundary=testboundary"},content=chunks())
                self.assertEqual(r.status_code,413,r.text)
            self.assertFalse(c.get("/api/health").json()["busy"])

    def test_explicit_fit_skips_all_tracking_without_weights(self):
        with TemporaryDirectory() as d,self.client() as c:
            root=Path(d);source=root/"video.mp4";make_video(source)
            with patch.object(web,"MODEL",root/"missing.pt"),patch.object(pipeline,"get_cache",side_effect=AssertionError("Tracking called for explicit fit")) as tracking:
                data=form_from_preview(c,"640x480 with fit full source with black bars")
                r=c.post("/api/jobs",files={"video":("video.mp4",source.read_bytes(),"video/mp4")},data=data)
                self.assertEqual(r.status_code,202,r.text)
                url="/api/jobs/"+r.json()["job_id"];j=wait(c,url)
                self.assertEqual(j["state"],"completed",j)
                self.assertTrue(j["result"]["tracking_skipped"])
                self.assertFalse(j["result"]["tracking_cache_reused"])
                self.assertIn("render_and_verify",j["result"]["stage_seconds"])
                tracking.assert_not_called()
                self.assertEqual(c.delete(url).status_code,200)
                r=c.post("/api/jobs",files={"video":("video.mp4",source.read_bytes(),"video/mp4")})
                self.assertEqual(r.status_code,503)

    def test_optional_reuse_avoids_second_detector_pass(self):
        with TemporaryDirectory() as d,self.client() as c:
            root=Path(d);source=root/"video.mp4";make_video(source)
            model=root/"model.pt";model.write_bytes(b"fixture")
            def detect(src,info,model_path,cut_threshold):
                cache,_,_=fixture(src,root/"detector_fixture",model_path)
                return cache
            with patch.object(web,"MODEL",model),patch.object(web,"REUSE_TRACKS",True),patch.object(web,"SHARED_TRACK_CACHE",root/"shared"),patch.object(tracking_cache,"detect",side_effect=detect) as detector:
                for i,prompt in enumerate(["640x480 with allow blurred fit fallback","360x640 with allow blurred fit fallback"]):
                    r=c.post("/api/jobs",files={"video":("video.mp4",source.read_bytes(),"video/mp4")},data=form_from_preview(c,prompt))
                    self.assertEqual(r.status_code,202,r.text)
                    url="/api/jobs/"+r.json()["job_id"];j=wait(c,url)
                    self.assertEqual(j["state"],"completed",j)
                    self.assertEqual(j["result"]["tracking_cache_reused"],bool(i))
                    self.assertEqual(c.delete(url).status_code,200)
                self.assertEqual(detector.call_count,1)

    def test_opt_in_cache_pruning(self):
        with TemporaryDirectory() as d:
            root=Path(d);now=time()
            old=root/"old.json";old.write_text("{}")
            os.utime(old,(now-CACHE_TTL_SECONDS-10,now-CACHE_TTL_SECONDS-10))
            for i in range(MAX_CACHE_FILES+2):
                f=root/f"fresh{i}.json";f.write_text("{}");os.utime(f,(now-i,now-i))
            prune_tracking_cache(root,now=now)
            self.assertFalse(old.exists())
            self.assertEqual(len(list(root.glob("*.json"))),MAX_CACHE_FILES)
            self.assertTrue((root/"fresh0.json").exists())

if __name__=="__main__":main(verbosity=2)
