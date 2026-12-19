"""Phase 130.2 scene review tests, including an empty-detection scene."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,sleep
from unittest import TestCase,main
from unittest.mock import patch
from PIL import Image
from io import BytesIO
import base64
from fastapi.testclient import TestClient
from . import app as web
from .backend.review_selection import review_plan,scene_summary
from .backend.advanced_layouts import validate_any_plan
from .backend.tracking_cache import video_description,save_new
from .backend.media import run
from .test_semantic import make_video

def det(tid,b):
    return dict(track_id=tid,bbox=b,confidence=.95)
def track(scene,frame,tid):return dict(scene_id=scene,frame_id=frame,kind="track",track_id=tid)
def manual(scene,frame,b):return dict(scene_id=scene,frame_id=frame,kind="manual",bbox=b)
def make_cache(rows):
    return dict(width=160,height=96,fps="30",total_frames=len(rows),source_sha256="a"*64,
                frames=[dict(frame_id=i,scene_id=sid,detections=ds) for i,(sid,ds) in enumerate(rows)])
def plan(c,anchors):return review_plan(c,anchors,.65,.35,(1080,1920))

def review_fixture(source,cache_dir,model):
    info=video_description(source);n=info["total_frames"]
    # A red target is tracked in the first shot, only a manual reference can be used in shot 2.
    frames=[dict(frame_id=i,scene_id=1 if i<n//2 else 2,
                 detections=[det(1,[10,8,55,90]),det(2,[100,8,145,90])] if i<n//2 else [])
            for i in range(n)]
    c=dict(schema="reframe-tracks-v1",**info,detector={"name":"synthetic_review_fixture"},frames=frames)
    p=Path(cache_dir)/"review_fixture.json";save_new(p,c)
    return c,p,False

def wait_state(client,url,states,timeout=60):
    start=monotonic()
    while monotonic()-start<timeout:
        j=client.get(url).json()
        if j["state"] in states:return j
        sleep(.08)
    raise AssertionError("Job timed out")

class SceneReviewTests(TestCase):
    def test_single_observation_and_manual_scene(self):
        # Only one track observation in scene 1, and zero in scene 2.
        c=make_cache([(1,[det(1,[10,10,50,90])] if i==2 else []) for i in range(6)]+[(2,[]) for _ in range(7)])
        s=scene_summary(c)
        self.assertEqual([x["tracked_frames"] for x in s],[1,0])
        self.assertEqual(s[0]["preview_frame"],2)
        p=plan(c,[track(1,2,1),manual(2,8,[105,10,145,90])])
        self.assertEqual(validate_any_plan(c,p),{"single_subject":13})
        self.assertEqual(p["crop_tracking_summary"]["detected_frames"],1)
        self.assertEqual(p["crop_tracking_summary"]["manual_anchor_frames"],1)
        self.assertEqual(p["crop_tracking_summary"]["edge_hold_frames"],11)
        self.assertGreater(p["frames"][6]["viewport"][0],p["frames"][5]["viewport"][0])
        self.assertIsNone(p["frames"][8]["bbox"]);self.assertIsNone(p["frames"][8]["visibility"])
        self.assertEqual(p["frames"][8]["manual_bbox"],[105,10,145,90])
    def test_long_missing_runs_require_more_references(self):
        c=make_cache([(1,[]) for _ in range(45)])
        with self.assertRaisesRegex(ValueError,"Scene 1: frames.*near frame"):plan(c,[manual(1,0,[10,8,50,90])])
        a=[manual(1,f,[10+f,8,50+f,90]) for f in [0,15,30,44]]
        p=plan(c,a)
        self.assertEqual(p["crop_tracking_summary"]["manual_anchor_frames"],4)
        self.assertEqual(p["crop_tracking_summary"]["interpolated_frames"],41)
        self.assertEqual(p["frames"][7]["estimated_bbox"],[17,8,57,90])
        self.assertGreater(p["frames"][-1]["viewport"][0],p["frames"][0]["viewport"][0])
    def test_id_changes_explicitly_and_scene_scoped(self):
        c=make_cache([(1,[det(7,[5,8,45,90]),det(9,[100,8,140,90])]) for _ in range(8)]+
                     [(2,[det(7,[5,8,45,90]),det(9,[100,8,140,90])]) for _ in range(6)])
        p=plan(c,[track(1,1,7),track(1,5,9),track(2,10,7)])
        self.assertEqual([j["selected_track_id"] for j in p["frames"]],[7]*5+[9]*3+[7]*6)
        with self.assertRaisesRegex(ValueError,"Scene 2"):plan(c,[track(1,1,7)])
        for a in [track(2,1,7),track(1,1,88),manual(1,1,[-1,0,3,3]),manual(1,1,[0,0,0,0])]:
            with self.assertRaises(ValueError):plan(c,[a])
        broken=deepcopy(p);broken["frames"][0]["viewport"]=[0,0,160,96]
        with self.assertRaises(ValueError):validate_any_plan(c,broken)
        broken=deepcopy(p);broken["source_sha256"]="wrong"
        with self.assertRaises(ValueError):validate_any_plan(c,broken)
    def test_api_preview_validation_render_audio_cleanup(self):
        with TemporaryDirectory() as d,TestClient(web.app,base_url="http://127.0.0.1") as client:
            root=Path(d);src=root/"fixture.mp4";make_video(src);model=root/"fake.pt";model.write_bytes(b"fixture")
            data=dict(review_mode="true",layout="crop_first",min_run="1",alpha="0.35",output_width="360",output_height="640")
            with patch.object(web,"MODEL",model),patch.object(web,"CLIP_MODEL",None),patch.object(web,"get_cache",side_effect=review_fixture):
                r=client.post("/api/jobs",files={"video":("fixture.mp4",src.read_bytes(),"video/mp4")},data=data)
                self.assertEqual(r.status_code,202,r.text)
                jid=r.json()["job_id"];url="/api/jobs/"+jid
                j=wait_state(client,url,{"review_ready","failed"});self.assertEqual(j["state"],"review_ready",j)
                self.assertFalse(web.BUSY);self.assertTrue((web.JOBS[jid]["directory"]/"source.mp4").exists())
                r=client.get(url+"/review");self.assertEqual(r.status_code,200,r.text);info=r.json()
                self.assertEqual(len(info["scenes"]),2)
                self.assertEqual(info["scenes"][1]["tracked_frames"],0)
                frame=info["scenes"][1]["preview_frame"]
                r=client.get(url+"/review/frame/"+str(frame));self.assertEqual(r.status_code,200,r.text[:200]);preview=r.json()
                self.assertEqual(preview["detections"],[])
                im=Image.open(BytesIO(base64.b64decode(preview["jpeg"])));self.assertEqual(im.size,(info["width"],info["height"]))
                self.assertEqual(client.get(url+"/review/frame/5000").status_code,422)
                anchors=[track(1,2,1),manual(2,frame,[100,8,145,90])]
                r=client.post(url+"/review/render",json={"source_sha256":"wrong","anchors":anchors})
                self.assertEqual(r.status_code,422,r.text)
                r=client.post(url+"/review/render",json={"source_sha256":info["source_sha256"],"anchors":anchors[:1]})
                self.assertEqual(r.status_code,422,r.text);self.assertIn("Scene 2",r.text)
                self.assertEqual(client.get(url).json()["state"],"review_ready")
                r=client.post(url+"/review/render",json={"source_sha256":info["source_sha256"],"anchors":anchors})
                self.assertEqual(r.status_code,202,r.text)
                j=wait_state(client,url,{"completed","failed"});self.assertEqual(j["state"],"completed",j)
                report=j["result"];n=info["total_frames"]
                self.assertEqual(report["layout_counts"],{"single_subject":n})
                self.assertEqual(report["crop_tracking_summary"]["manual_anchor_frames"],1)
                self.assertEqual(report["crop_tracking_summary"]["detected_frames"],n//2)
                self.assertTrue(report["media_verification"]["audio_preserved"])
                self.assertFalse(report["identity_verified"])
                self.assertEqual(client.get(url+"/video").status_code,200)
                self.assertEqual(client.get(url+"/report").json(),report)
                # Verify the actual encoded pixels changed crop target at the scene cut.
                out=web.JOBS[jid]["directory"]/"result"/"reframed.mp4"
                raw=run(["ffmpeg","-nostdin","-v","error","-threads","1","-i",out,"-vf","select=eq(n\\,0)+eq(n\\,"+str(n//2)+"),scale=1:1","-fps_mode","vfr","-pix_fmt","rgb24","-f","rawvideo","pipe:1"])
                self.assertEqual(len(raw),6)
                self.assertGreater(raw[0],raw[2]);self.assertGreater(raw[5],raw[3])
                self.assertNotIn("review_cache",web.JOBS[jid])
                self.assertFalse((web.JOBS[jid]["directory"]/"source.mp4").exists())
                self.assertEqual(client.delete(url).status_code,200)
    def test_review_cancel_removes_pending_source(self):
        with TemporaryDirectory() as d,TestClient(web.app,base_url="http://127.0.0.1") as c:
            root=Path(d);src=root/"fixture.mp4";make_video(src);model=root/"fake.pt";model.write_bytes(b"fixture")
            with patch.object(web,"MODEL",model),patch.object(web,"get_cache",side_effect=review_fixture):
                r=c.post("/api/jobs",files={"video":("fixture.mp4",src.read_bytes(),"video/mp4")},data={"review_mode":"true","layout":"crop_first","min_run":"1"})
                self.assertEqual(r.status_code,202,r.text)
                jid=r.json()["job_id"];url="/api/jobs/"+jid
                self.assertEqual(wait_state(c,url,{"review_ready","failed"})["state"],"review_ready")
                directory=web.JOBS[jid]["directory"]
                self.assertEqual(c.delete(url).status_code,200)
                self.assertFalse(directory.exists())
                self.assertEqual(c.get(url).status_code,404)

if __name__=="__main__":main(verbosity=2)
