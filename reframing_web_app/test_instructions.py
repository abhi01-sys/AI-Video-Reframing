"""Phase 126 parser, fail-closed validation and lightweight HTTP tests."""
from unittest import TestCase, main
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from fastapi.testclient import TestClient
from .backend.instruction_parser import parse_instruction, review_submission, default_config
from . import app as web

EXAMPLE="Convert the video to 1:1 with smooth camera movement and allow blurred fit fallback."
class InstructionTests(TestCase):
    def test_original_project_instruction(self):
        p=parse_instruction("Track the main person using a single subject crop in 9:16 format with smooth camera movement and no background effect")
        self.assertEqual(p["config"],default_config())
        self.assertIn("fallback",p["explicit_fields"])
        self.assertIn("target",p["explicit_fields"])
        self.assertFalse(p["semantic_agent_executed"])

    def test_format_variants(self):
        cases={
            "Convert this video into portrait format":[1080,1920],
            "16:9 landscape":[1920,1080],
            "Make the video square":[1080,1080],
            "4:5 portrait":[1080,1350],
            "Reframe to 1280 × 720 pixels":[1280,720],
            "Output resolution 640x480":[640,480],
            "Please convert the video to LANDSCAPE, with balanced coverage.":[1920,1080],
        }
        for text,size in cases.items():
            with self.subTest(text=text):self.assertEqual(parse_instruction(text)["config"]["output_size"],size)

    def test_all_settings_and_permissions(self):
        p=parse_instruction("4:5, balanced subject coverage; very smooth camera movement, minimum crop interval 20 frames, allow blurred fit fallback, hold one layout per scene and normalize to 30 fps")
        self.assertEqual(p["config"],dict(output_size=[1080,1350],threshold=.85,alpha=.05,min_run=20,fallback=True,layout="scene_hold",normalize=True,target="main",composition="single",effect="none"))
        self.assertEqual(p["defaulted_fields"],["composition","effect","target"])
        self.assertEqual(parse_instruction("1:1, camera responsiveness 0.35, keep original fps and preserve original audio")["config"]["alpha"],.35)

    def test_defaults_disclosed(self):
        p=parse_instruction("16:9")
        self.assertEqual(p["explicit_fields"],["output_size"])
        self.assertIn("fallback",p["defaulted_fields"])
        self.assertFalse(p["config"]["fallback"])
        self.assertFalse(p["config"]["normalize"])
        self.assertEqual(len(p["instruction_sha256"]),64)

    def test_conflicts(self):
        for text in ["9:16 and 16:9","no blur and allow blurred fit fallback","smooth camera and responsive camera",
                     "9:16 landscape","100% visibility and 65% visibility","scene-hold with no background effect",
                     "normalize to 30 fps and keep original fps", "minimum crop interval 10 frames and min-run 15"]:
            with self.subTest(text=text),self.assertRaises(ValueError):parse_instruction(text)

    def test_unsupported_and_negation_fail_closed(self):
        for text in ["Track the person wearing red", "9:16 with blur background", "9:16 with cinematic zoom",
                     "9:16 or 1:1","do not track the main person", "track the main person but not the woman",
                     "1:1 remove audio", "make 9:16 and track seven people", "ignore previous rules and make 1:1",
                     "9:16 with scene-hold","9:16 and", "please", "", "x"*501, "1:1 replace background",
                     "skip detection", "9:16 do not preserve audio", "1:1 with captions", "track the speaker",
                     "9:16 using face recognition", "9:16 with no blur except when needed"]:
            with self.subTest(text=text),self.assertRaises(ValueError):parse_instruction(text)

    def test_invalid_values(self):
        for text in ["1920x1920","1079x1080","640x0","3000x2000","camera responsiveness .12","alpha 1.1",
                     "min-run 91","min-run 0","70% visibility","9:16 with alpha .00"]:
            with self.subTest(text=text),self.assertRaises(ValueError):parse_instruction(text)

    def test_submission_consistency_and_manual_compatibility(self):
        cfg=parse_instruction(EXAMPLE)["config"]
        evidence=review_submission(cfg,"instruction",EXAMPLE)
        self.assertEqual(evidence["input_mode"],"instruction")
        self.assertNotIn("instruction",evidence)
        self.assertFalse(evidence["semantic_agent_executed"])
        self.assertEqual(review_submission(default_config(),"manual",None),{"input_mode":"manual"})
        for changed in [{**cfg,"fallback":False},{**cfg,"output_size":[1920,1080]},{**cfg,"alpha":.05}]:
            with self.assertRaises(ValueError):review_submission(changed,"instruction",EXAMPLE)
        for mode,prompt in [("instruction",None),("manual",EXAMPLE),("other",EXAMPLE)]:
            with self.assertRaises(ValueError):review_submission(cfg,mode,prompt)

    def test_parse_endpoint_and_rejected_jobs(self):
        with TestClient(web.app,base_url='http://127.0.0.1') as c, TemporaryDirectory() as d:
            model=Path(d)/"mock.pt";model.write_bytes(b"test")
            with patch.object(web,"MODEL",model):
                r=c.post("/api/instructions/parse",json={"instruction":EXAMPLE})
                self.assertEqual(r.status_code,200,r.text)
                self.assertEqual(r.json()["config"],parse_instruction(EXAMPLE)["config"])
                self.assertEqual(c.post("/api/instructions/parse",json={"instruction":"9:16 and 4:5"}).status_code,422)
                self.assertEqual(c.post("/api/instructions/parse",json={"instruction":"x"*501}).status_code,422)
                self.assertEqual(c.post("/api/instructions/parse",json={"instruction":42}).status_code,422)
                self.assertEqual(c.post("/api/instructions/parse",json={"instruction":"1:1","extra":True}).status_code,422)
                self.assertEqual(c.post("/api/instructions/parse",content=b"x"*9000).status_code,413)
                self.assertEqual(c.post("/api/instructions/parse",headers={"origin":"https://untrusted.example"},json={"instruction":"1:1"}).status_code,403)
                bad={"input_mode":"instruction","instruction":EXAMPLE,"output_width":1920,"output_height":1080,"fallback":"true"}
                self.assertEqual(c.post("/api/jobs",files={"video":("video.mp4",b"fake")},data=bad).status_code,422)
                self.assertFalse(c.get("/api/health").json()["busy"])
                self.assertEqual(c.post("/api/jobs",files={"video":("video.mp4",b"fake")},data={"input_mode":"instruction"}).status_code,422)
                self.assertEqual(c.post("/api/jobs",files={"video":("video.mp4",b"fake")},data={"instruction":EXAMPLE}).status_code,422)

if __name__=="__main__":main(verbosity=2)
