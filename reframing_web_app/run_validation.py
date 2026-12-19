"""Repeatable test runner and machine-readable diagnostic evidence (Phase 129+)."""
import argparse,json,sys,unittest,subprocess,shutil
from pathlib import Path
from time import perf_counter
from datetime import datetime,timezone
import importlib.util

MODULES=["test_formats","test_instructions","test_app","test_semantic","test_advanced","test_e2e","test_hardening","test_crop_first","test_review_selection"]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,default=Path("output/benchmarks/phase129_validation.json"))
    a=p.parse_args()
    if a.report.exists():p.error("Choose a new validation report path.")
    start=perf_counter();package=__package__
    names=[package+"."+m for m in MODULES if importlib.util.find_spec(package+"."+m)]
    suite=unittest.defaultTestLoader.loadTestsFromNames(names)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if shutil.which("node"):
        proc=subprocess.run(["node",str(Path(__file__).with_name("test_ui_state.js"))],capture_output=True,text=True,timeout=30)
        review=subprocess.run(["node",str(Path(__file__).with_name("test_review_ui.js"))],capture_output=True,text=True,timeout=30)
        node={"status":"passed" if proc.returncode==0 and review.returncode==0 else "failed",
              "stdout":proc.stdout+review.stdout,"stderr":proc.stderr+review.stderr}
    else:node={"status":"skipped","reason":"Node not installed"}
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"phase":"130.2",
            "test_modules":names,"python_tests_run":result.testsRun,"failures":len(result.failures),
            "errors":len(result.errors),"skipped":len(result.skipped),"python_passed":result.wasSuccessful(),
            "node_mock_dom":node,"seconds":perf_counter()-start,
            "synthetic_fixture_tracking":True,"real_yolo_clip_sam_inference_verified":False,
            "real_browser_visual_verified":False,"public_deployment_authorized":False,
            "validation_passed":result.wasSuccessful() and node["status"]!="failed"}
    a.report.parent.mkdir(parents=True,exist_ok=True)
    with a.report.open("x",encoding="utf-8") as f:json.dump(record,f,indent=2)
    print(json.dumps(record,indent=2))
    return 0 if record["validation_passed"] else 1
if __name__=="__main__":sys.exit(main())
