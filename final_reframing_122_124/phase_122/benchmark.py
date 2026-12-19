"""Phase 122.1–122.4: multi-video cached benchmark, preset ablations and aggregate report."""
import argparse
import csv
from pathlib import Path
from time import perf_counter
from ..phase_123.tracking_cache import get_cache,load,save_new,reference_boxes
from ..phase_123.planning import adaptive_plan,baseline_plan
from ..phase_123.media import sha256
from ..phase_123.rendering import render_movie
from ..phase_123.policy_geometry_validator import require
from .metrics import metrics,compare,aggregate

# Strict/balanced do not authorize background effects. Their abstentions remain in coverage denominators.
CONFIGS={
 "flex_mixed":dict(threshold=.65,alpha=.1,allow_partial=True,allow_fallback=True,layout_policy="mixed"),
 "flex_no_smoothing":dict(threshold=.65,alpha=1.,allow_partial=True,allow_fallback=True,layout_policy="mixed"),
 "flex_no_fallback":dict(threshold=.65,alpha=.1,allow_partial=True,allow_fallback=False,layout_policy="mixed"),
 "balanced_mixed":dict(threshold=.85,alpha=.1,allow_partial=True,allow_fallback=False,layout_policy="mixed"),
 "strict_mixed":dict(threshold=1.,alpha=.1,allow_partial=False,allow_fallback=False,layout_policy="mixed"),
 "flex_scene_hold":dict(threshold=.65,alpha=.1,allow_partial=True,allow_fallback=True,layout_policy="scene_hold"),
}

def evaluate_clip(cache,references):
    begin=perf_counter();base=baseline_plan(cache); base_metrics=metrics(cache,base,references)
    plans={"baseline":base};variants={"baseline":dict(metrics=base_metrics[0],config={"alpha":.25})}
    metric_tuples={}
    for name,config in CONFIGS.items():
        t=perf_counter();plan=adaptive_plan(cache,**config);result=metrics(cache,plan,references)
        variants[name]=dict(config=config,metrics=result[0],paired_vs_baseline=compare(base_metrics,result),
                            planning_evaluation_seconds=perf_counter()-t)
        plans[name]=plan
        metric_tuples[name]=result
    # Smoothing-only paired comparison excludes layout changes by design.
    return plans,variants,compare(metric_tuples["flex_no_smoothing"],metric_tuples["flex_mixed"]),perf_counter()-begin

def execute(sources,model,cache_dir,directory,ref_dir=None,render=False):
    directory=Path(directory);require(not directory.exists(),"Choose a new benchmark directory")
    sources=[Path(x).resolve() for x in sources]
    require(len(sources)>=2,"At least two source clips required; add distinct videos to input/")
    directory.mkdir(parents=True,exist_ok=False)
    records=[]; seen=set()
    for source in sources:
        record=dict(filename=source.name,status="failed")
        try:
            digest=sha256(source)
            require(digest not in seen,"Duplicate source video (identical SHA256)")
            seen.add(digest);record["source_sha256"]=digest
            cache,path,reused=get_cache(source,cache_dir,model);cache_digest=sha256(path)
            require(cache["source_sha256"]==digest,"Source changed before cache lookup")
            reference=None;ref_sha=None
            if ref_dir is not None:
                rf=Path(ref_dir)/f"{digest}.json"
                if rf.exists(): reference=load(rf);ref_sha=sha256(rf)
            refs,typ=reference_boxes(cache,reference)
            plans,variants,ablation,t= evaluate_clip(cache,refs)
            clipdir=directory/digest[:16];clipdir.mkdir(exist_ok=False)
            record.update(status="completed",source_sha256=digest,width=cache["width"],height=cache["height"],
                          fps=cache["fps"],frames=cache["total_frames"],reference_type=typ,
                          reference_sha256=ref_sha,reference_frames=len(refs),detector=cache["detector"],
                          tracking_cache_sha256=cache_digest,cache_reused=reused,tracking_seconds_original=cache.get("tracking_seconds"),
                          replay_evaluation_seconds=t,variants=variants,smoothing_only_comparison=ablation)
            save_new(clipdir/"plans.json",plans)
            if render:
                record["rendering"]={}
                for name in ("baseline","flex_mixed","flex_scene_hold"):
                    try: record["rendering"][name]=render_movie(source,cache,plans[name],clipdir/f"{name}.mp4")
                    except Exception as exc: record["rendering"][name]=dict(diagnostic_execution_passed=False,error=f"{type(exc).__name__}: {exc}")
            require(sha256(source)==digest and sha256(path)==cache_digest,"Source/cache changed during benchmark")
            save_new(clipdir/"clip_report.json",record)
        except Exception as exc:
            record.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        records.append(record)
        print(f"{source.name}: {record['status']}",flush=True)
    completed=[r for r in records if r["status"]=="completed"]
    report=dict(phase="122",protocol="cached_detector_replay_v1",attempted_clips=len(records),completed_clips=len(completed),
                multi_video_geometry_evaluation_passed=sum(r["reference_frames"]>0 for r in completed)>=2,
                clips_with_reference_geometry=sum(r["reference_frames"]>0 for r in completed),
                all_attempted_completed=len(completed)==len(records),
                reference_warning="Tracker proxy is not independently annotated; adaptive shares scene primary reference.",
                timing_scopes_equivalent=False,original_semantic_agent_executed=False,
                render_requested=render,all_requested_renders_verified=bool(render and len(completed)==len(records) and
                      all(all(x.get("diagnostic_execution_passed") for x in r.get("rendering",{}).values()) and len(r.get("rendering",{}))==3 for r in completed)),
                production_execution_authorized=False,videos=records,aggregate=aggregate(records))
    save_new(directory/"multi_video_report.json",report)
    columns=["filename","source_sha256","reference_type","variant","total_frames","renderable_frames","reference_scored_frames",
             "crop_frames","fit_frames","abstain_frames","common_reference_frames","mean_difference_pp","within_scene_layout_switches",
             "common_crop_motion_pairs","baseline_motion_px","candidate_motion_px"]
    with (directory/"results.csv").open("x",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader()
        for r in completed:
            for name,v in r["variants"].items():
                m=v["metrics"];c=m["layout_counts"];pa=v.get("paired_vs_baseline",{})
                writer.writerow(dict(filename=r["filename"],source_sha256=r["source_sha256"],reference_type=r["reference_type"],
                 variant=name,total_frames=m["total_frames"],renderable_frames=m["renderable_frames"],
                 reference_scored_frames=m["reference_scored_frames"],crop_frames=c.get("single_subject",0),fit_frames=c.get("fit_with_blur",0),
                 abstain_frames=c.get("abstain",0),common_reference_frames=pa.get("common_reference_frames"),mean_difference_pp=pa.get("mean_difference_pp"),
                 within_scene_layout_switches=m["within_scene_layout_switches"],common_crop_motion_pairs=pa.get("common_crop_motion_pairs"),
                 baseline_motion_px=pa.get("baseline_motion_px"),candidate_motion_px=pa.get("candidate_motion_px")))
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir",type=Path,default=Path("input"));p.add_argument("--videos",type=Path,nargs="+")
    p.add_argument("--model",type=Path,default=Path("yolo11n.pt"))
    p.add_argument("--cache-dir",type=Path,default=Path("output/benchmarks/final_tracking_cache"))
    p.add_argument("--reference-dir",type=Path);p.add_argument("--directory",type=Path,required=True)
    p.add_argument("--render",action="store_true",help="Render and verify three full-video variants per clip; CPU intensive")
    a=p.parse_args()
    sources=a.videos or sorted(x for x in a.input_dir.iterdir() if x.is_file() and x.suffix.lower() in (".mp4",".mov",".mkv",".avi"))
    report=execute(sources,a.model,a.cache_dir,a.directory,a.reference_dir,a.render)
    print({k:v for k,v in report.items() if k not in ("videos","aggregate")})
    return 0 if report["multi_video_geometry_evaluation_passed"] and report["all_attempted_completed"] and (not a.render or report["all_requested_renders_verified"]) else 1
if __name__=="__main__": raise SystemExit(main())
