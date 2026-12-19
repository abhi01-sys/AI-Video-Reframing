"""Phase 123: standalone CPU single-subject diagnostic integration."""
import argparse
from pathlib import Path
from time import perf_counter
from .tracking_cache import get_cache,load,save_new
from .planning import adaptive_plan,validate_plan
from .rendering import render_movie
from .media import sha256
from .policy_geometry_validator import require

def run_pipeline(source,cache_dir,model,outdir,threshold,alpha,min_run,partial,fallback,layout,overrides_path=None):
    outdir=Path(outdir); require(not outdir.exists(),"Choose a new output directory")
    start=perf_counter()
    cache,path,reused=get_cache(source,cache_dir,model); cache_digest=sha256(path)
    overrides=None; override_hash=None
    if overrides_path:
        ov=load(overrides_path)
        require(ov.get("schema")=="reframe-selection-v1" and ov.get("source_sha256")==cache["source_sha256"],
                "Scene-subject override source mismatch")
        overrides=ov["scene_tracks"];override_hash=sha256(overrides_path)
    plan=adaptive_plan(cache,threshold,alpha,min_run,partial,fallback,layout,overrides)
    counts=validate_plan(cache,plan)
    outdir.mkdir(parents=True,exist_ok=False)
    save_new(outdir/"plan.json",plan)
    report=dict(phase="123",stage="planned",source_sha256=cache["source_sha256"],tracking_cache_sha256=cache_digest,
                tracking_cache_reused=reused,detector=cache["detector"],selection_override_sha256=override_hash,
                selected_tracks=plan["selected_tracks"],layout_counts=counts,config={k:v for k,v in plan.items() if k not in ("frames","selected_tracks")},
                semantic_agent_executed=False,production_execution_authorized=False,visual_quality_verified=False)
    try:
        require(not counts.get("abstain"),"Unresolved abstentions: no complete video authorized")
        report["render"]=render_movie(source,cache,plan,outdir/"reframed.mp4")
        require(sha256(path)==cache_digest and sha256(source)==cache["source_sha256"],"Input changed during execution")
        report["stage"]="diagnostic_completed"
    except Exception as exc:
        report.update(stage="blocked_or_failed",error=f"{type(exc).__name__}: {exc}")
    report["elapsed_seconds"]=perf_counter()-start
    save_new(outdir/"integration_report.json",report)
    print({k:v for k,v in report.items() if k not in ("render","detector","selected_tracks")})
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True,type=Path);p.add_argument("--model",type=Path,default=Path("yolo11n.pt"))
    p.add_argument("--cache-dir",type=Path,default=Path("output/benchmarks/final_tracking_cache"))
    p.add_argument("--directory",required=True,type=Path);p.add_argument("--threshold",type=float,default=.65)
    p.add_argument("--alpha",type=float,default=.1);p.add_argument("--min-run",type=int,default=15)
    p.add_argument("--allow-partial",action="store_true");p.add_argument("--allow-fallback",action="store_true")
    p.add_argument("--layout",choices=["mixed","scene_hold"],default="scene_hold")
    p.add_argument("--selection",type=Path,help="Optional source-bound per-scene subject overrides")
    a=p.parse_args()
    r=run_pipeline(a.source,a.cache_dir,a.model,a.directory,a.threshold,a.alpha,a.min_run,
                   a.allow_partial,a.allow_fallback,a.layout,a.selection)
    return 0 if r["stage"]=="diagnostic_completed" else 1
if __name__=="__main__": raise SystemExit(main())
