"""Phase 125: aspect-ratio-aware CPU single-subject diagnostic integration."""
import argparse
from pathlib import Path
from time import perf_counter
from .tracking_cache import get_cache,load,save_new,video_description
from .planning import adaptive_plan,validate_plan
from .rendering import render_movie
from .media import sha256
from .policy_geometry_validator import require
from .formats import DEFAULT_OUTPUT_SIZE, validate_output_size
from .semantic_selection import TARGETS, valid_target, select_semantic_tracks
from .advanced_layouts import build_plan,validate_any_plan,COMPOSITIONS,EFFECTS
from .background_effects import MAX_SAM_FRAMES

def run_pipeline(source,cache_dir,model,outdir,threshold,alpha,min_run,partial,fallback,layout,overrides_path=None,output_size=DEFAULT_OUTPUT_SIZE,target="main",clip_model=None,composition="single",effect="none",sam_model=None):
    outdir=Path(outdir); require(not outdir.exists(),"Choose a new output directory")
    output_size=validate_output_size(output_size)
    start=perf_counter()
    tracking_start=perf_counter()
    tracking_skipped=composition in ("fit_blur","fit_black")
    if tracking_skipped:
        require(target=="main" and overrides_path is None and effect=="none","Explicit fit does not track a target")
        info=video_description(source)
        cache=dict(schema="reframe-tracks-v1",**info,detector={"name":"none; explicit full-source fit"},
                   frames=[dict(frame_id=i,scene_id=1,detections=[]) for i in range(info["total_frames"])])
        path=None;reused=False;cache_digest=None
    else:
        cache,path,reused=get_cache(source,cache_dir,model);cache_digest=sha256(path)
    tracking_seconds=perf_counter()-tracking_start
    semantic_start=perf_counter()
    overrides=None; override_hash=None
    if overrides_path:
        ov=load(overrides_path)
        require(ov.get("schema")=="reframe-selection-v1" and ov.get("source_sha256")==cache["source_sha256"],
                "Scene-subject override source mismatch")
        overrides=ov["scene_tracks"];override_hash=sha256(overrides_path)
    require(valid_target(target),"Unsupported target")
    semantic_evidence=None
    if target!="main":
        require(overrides is None,"Choose either semantic target or explicit scene overrides")
        overrides,semantic_evidence=select_semantic_tracks(source,cache,target,clip_model)
    semantic_seconds=perf_counter()-semantic_start
    planning_start=perf_counter()
    if effect=="sam_blur":
        require(cache["total_frames"]<=MAX_SAM_FRAMES,"SAM effect is limited to 90 frames on CPU")
        require(sam_model is not None and Path(sam_model).is_file(),"Local SAM weights required")
    plan=build_plan(cache,threshold,alpha,min_run,partial,fallback,layout,overrides,output_size,composition,effect)
    counts=validate_any_plan(cache,plan)
    outdir.mkdir(parents=True,exist_ok=False)
    save_new(outdir/"plan.json",plan)
    report=dict(phase="130.1",stage="planned",source_sha256=cache["source_sha256"],tracking_cache_sha256=cache_digest,
                tracking_cache_reused=reused,tracking_skipped=tracking_skipped,stage_seconds={"tracking_or_timeline":tracking_seconds,"semantic":semantic_seconds,"planning":perf_counter()-planning_start},detector=cache["detector"],selection_override_sha256=override_hash,
                selected_tracks=plan["selected_tracks"],layout_counts=counts,config={k:v for k,v in plan.items() if k not in ("frames","selected_tracks")},
                semantic_agent_executed=False,semantic_selection=semantic_evidence,production_execution_authorized=False,visual_quality_verified=False)
    if "crop_tracking_summary" in plan:report["crop_tracking_summary"]=plan["crop_tracking_summary"]
    try:
        require(not counts.get("abstain"),"Unresolved abstentions: no complete video authorized")
        report["render"]=render_movie(source,cache,plan,outdir/"reframed.mp4",sam_model=sam_model)
        require((path is None or sha256(path)==cache_digest) and sha256(source)==cache["source_sha256"],"Input changed during execution")
        report["stage_seconds"]["render_and_verify"]=report["render"]["render_seconds"]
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
    p.add_argument("--layout",choices=["mixed","scene_hold","crop_first"],default="scene_hold")
    p.add_argument("--selection",type=Path,help="Optional source-bound per-scene subject overrides")
    p.add_argument("--output-width",type=int,default=DEFAULT_OUTPUT_SIZE[0])
    p.add_argument("--output-height",type=int,default=DEFAULT_OUTPUT_SIZE[1])
    p.add_argument("--target",default="main",help="Built-in target or description:<appearance text>")
    p.add_argument("--clip-model",type=Path,default=None)
    p.add_argument("--composition",choices=COMPOSITIONS,default="single")
    p.add_argument("--effect",choices=EFFECTS,default="none")
    p.add_argument("--sam-model",type=Path,default=None)
    a=p.parse_args()
    r=run_pipeline(a.source,a.cache_dir,a.model,a.directory,a.threshold,a.alpha,a.min_run,
                   a.allow_partial,a.allow_fallback,a.layout,a.selection,output_size=(a.output_width,a.output_height),target=a.target,clip_model=a.clip_model,composition=a.composition,effect=a.effect,sam_model=a.sam_model)
    return 0 if r["stage"]=="diagnostic_completed" else 1
if __name__=="__main__": raise SystemExit(main())
