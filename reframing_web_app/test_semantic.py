from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch
from time import monotonic,sleep
from fastapi.testclient import TestClient
from . import app as web
from .backend import integrated_pipeline as pipeline
from .backend.tracking_cache import video_description,save_new
from .backend.media import run
from .backend.semantic_selection import select_semantic_tracks,choose_from_scores,sample_requests
from .backend.instruction_parser import parse_instruction

def fixture(source,cache_dir,model):
    info=video_description(source)
    ds=[{"track_id":1,"bbox":[10,8,55,90],"confidence":.95},
        {"track_id":2,"bbox":[100,8,145,90],"confidence":.98}]
    cache=dict(schema="reframe-tracks-v1",**info,detector={"name":"synthetic_person_tracks"},frames=[
        {"frame_id":i,"scene_id":1,"detections":ds} for i in range(info["total_frames"])])
    path=Path(cache_dir)/"fixture.json";save_new(path,cache)
    return cache,path,True

def make_video(path):
    run(["ffmpeg","-nostdin","-v","error","-f","lavfi","-i","color=black:size=160x96:rate=30:duration=0.6",
         "-f","lavfi","-i","sine=frequency=440:sample_rate=48000:duration=0.6",
         "-vf","drawbox=x=10:y=8:w=45:h=82:color=red:t=fill,drawbox=x=100:y=8:w=45:h=82:color=blue:t=fill",
         "-c:v","libx264","-pix_fmt","yuv420p","-c:a","aac","-threads","2",path])

class SemanticTests(TestCase):
    def test_intent_target_and_conflict(self):
        self.assertEqual(parse_instruction("Track the person wearing a red shirt in 1:1")["config"]["target"],"red_shirt")
        self.assertEqual(parse_instruction("Follow the person holding a mobile phone in 9:16")["config"]["target"],"holding_phone")
        with self.assertRaises(ValueError):parse_instruction("Track the main person and track the person wearing a red shirt")

    def test_abstain_scores(self):
        tracks={1:[1,2]}
        for scores in [{(1,1):[(0,.4),(1,.4)],(1,2):[(0,.38),(1,.38)]},
                       {(1,1):[(0,.1),(1,.1)],(1,2):[(0,.05),(1,.05)]}]:
            with self.assertRaises(ValueError):choose_from_scores(tracks,scores,.35,.15)

    def test_actual_color_selection_and_job(self):
        with TemporaryDirectory() as d,TestClient(web.app,base_url='http://127.0.0.1') as c:
            root=Path(d);src=root/"colors.mp4";make_video(src)
            model=root/"fake.pt";model.write_bytes(b"fixture")
            cache,_,_=fixture(src,root/"cache",model)
            a,report=select_semantic_tracks(src,cache,"red_shirt")
            self.assertEqual(a,{"1":1});self.assertEqual(report["scored_crops"],6)
            b,_=select_semantic_tracks(src,cache,"blue_shirt");self.assertEqual(b,{"1":2})
            with self.assertRaises(ValueError):select_semantic_tracks(src,cache,"green_shirt")
            with self.assertRaises(ValueError):select_semantic_tracks(src,cache,"holding_phone")
            prompt="Track the person wearing a red shirt in 1:1 with smooth camera movement and allow blurred fit fallback."
            with patch.object(web,"MODEL",model),patch.object(pipeline,"get_cache",side_effect=fixture):
                r=c.post("/api/jobs",files={"video":("colors.mp4",src.read_bytes(),"video/mp4")},data={
                    "input_mode":"instruction","instruction":prompt,"target":"red_shirt","output_width":"1080","output_height":"1080","fallback":"true"})
                self.assertEqual(r.status_code,202,r.text)
                url="/api/jobs/"+r.json()["job_id"];deadline=monotonic()+60
                while monotonic()<deadline:
                    j=c.get(url).json()
                    if j["state"] in ("completed","failed"):break
                    sleep(.1)
                self.assertEqual(j["state"],"completed",j)
                result=j["result"]
                self.assertEqual(result["selected_tracks"],{"1":1})
                self.assertEqual(result["semantic_selection"]["method"],"torso_hsv_heuristic")
                self.assertTrue(result["media_verification"]["audio_preserved"])
                self.assertEqual(c.delete(url).status_code,200)

if __name__=="__main__":main(verbosity=2)
