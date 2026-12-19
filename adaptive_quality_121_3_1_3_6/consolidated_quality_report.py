"""121.3.1.3.6.6: One-command evaluation of the completed adaptive diagnostic."""
import argparse
from collections import Counter
from pathlib import Path
import json
import csv
import os
from tempfile import TemporaryDirectory
from math import log10
from PIL import Image, ImageDraw, ImageChops, ImageStat
from policy_geometry_validator import require, authorize
from mixed_layout_trajectory import build_plan, load, result
from adaptive_frame_renderer import render_frame
from output_audio_verifier import run, sha256
from subject_visibility_evaluation import evaluate
from camera_motion_evaluation import matched_motion
from layout_transition_evaluation import transitions
from baseline_adaptive_comparison import baseline_windows,compare
from source_provenance_verification import verify_report_links,verify_media,verify_unchanged

ROOT=Path(__file__).resolve().parent
FILES=dict(integration="visibility_policy_integration.json",viewport="visibility_viewport.json",
           trajectory="visibility_trajectory.json",diagnostic="adaptive_diagnostic.json",
           baseline_metrics="baseline_frame_metrics.json",baseline_summary="baseline_summary.json",
           feasibility="crop_feasibility.json")

def read_inputs(folder):
    paths={k:folder/name for k,name in FILES.items()}
    # Bundle manifest pins the snapshot contents; this is not evidence from the original generation.
    manifest=load(folder/"snapshot_manifest.json")
    require(set(manifest)==set(paths),"Snapshot manifest entries mismatch")
    require(all(sha256(path)==manifest[k] for k,path in paths.items()),"Snapshot input checksum mismatch")
    return paths,{k:load(v) for k,v in paths.items()}

def evaluate_metadata(folder):
    paths,data=read_inputs(folder)
    audit=data["diagnostic"]; bs=data["baseline_summary"]
    policy=authorize(audit["policy"],allow_partial=True,allow_fallback=True)
    size=data["feasibility"]["source_resolution"]; fps=audit["output_audio_verification"]["fps"]
    plan=build_plan(data["integration"],data["viewport"],data["trajectory"],policy,size,audit["alpha"])
    require(plan["complete_renderable"],"Diagnostic timeline is incomplete")
    links=verify_report_links(audit,bs,paths,plan)
    views=baseline_windows(data["baseline_metrics"],bs,size,plan["total_frames"],fps)
    vis=evaluate(plan,data["feasibility"])
    motion=matched_motion(plan,result(data["viewport"],policy)["frames"],views,fps)
    layout=transitions(plan,fps)
    comparison=compare(vis,views,plan["total_frames"],bs,audit)
    report=dict(phase="121.3.1.3.6",geometry_evaluation_passed=True,
                local_media_evaluation_passed=False,production_execution_authorized=False,
                rendering_verified=False,visual_quality_verified=False,
                source_identity_verified=False,policy=plan["policy"],alpha=plan["alpha"],threshold=plan["threshold"],
                frame_count=plan["total_frames"],subject_visibility={k:v for k,v in vis.items() if k!="rows"},
                camera_motion=motion,layout_transitions=layout,
                baseline_comparison={k:v for k,v in comparison.items() if k!="rows"},
                provenance=links)
    return report,plan,comparison["rows"],views,policy,audit,paths

def select_frames(path,ids,size):
    """Use frame indices (not random timestamp seeks), preserving source order."""
    require(ids and ids==sorted(set(ids)),"Review frame IDs must be sorted and unique")
    w,h=size
    expr="+".join(f"eq(n\\,{i})" for i in ids)
    data=run(["ffmpeg","-nostdin","-v","error","-xerror","-noautorotate","-i",path,
              "-map","0:v:0","-an","-vf","select="+expr,
              "-fps_mode","passthrough","-pix_fmt","rgb24","-f","rawvideo","-"])
    stride=w*h*3
    require(len(data)==len(ids)*stride,"Selected-frame decode count/size mismatch")
    return {i:Image.frombytes("RGB",(w,h),data[j*stride:(j+1)*stride]) for j,i in enumerate(ids)}

def fidelity(expected,actual):
    require(expected.size==actual.size and expected.mode==actual.mode=="RGB","Fidelity image mismatch")
    diff=ImageChops.difference(expected,actual)
    stat=ImageStat.Stat(diff)
    mae=sum(stat.mean)/3; mse=sum(x*x for x in stat.rms)/3
    return dict(rgb_mae=mae,rgb_psnr_db=None if mse==0 else 10*log10(255**2/mse),pixels_identical=mse==0)

def media_review(source,adaptive,baseline,plan,views,policy,ids,out):
    """Inspect actual decoded outputs and compare samples to the reconstructed render."""
    sources=select_frames(source,ids,plan["source_size"])
    adapt=select_frames(adaptive,ids,plan["output_size"])
    base=select_frames(baseline,ids,plan["output_size"])
    # The sheet keeps the landscape source visible and labels both portrait outputs.
    row_h=310; canvas=Image.new("RGB",(930,42+row_h*len(ids)),(247,247,247))
    draw=ImageDraw.Draw(canvas)
    for x,label in ((12,"Source + geometry"),(475,"Baseline"),(700,"Adaptive")):
        draw.text((x,14),label,fill=(15,15,15))
    samples=[]
    for row,i in enumerate(ids):
        job=plan["frames"][i]; src=sources.pop(i); aa=adapt.pop(i); bb=base.pop(i)
        expect=render_frame(src,job,policy,plan["source_size"],plan["output_size"])
        samples.append(dict(frame_id=i,layout=job["layout"],**fidelity(expect,aa)))
        y=42+row_h*row
        draw.text((12,y+4),f"Frame {i} | Scene {job['scene_id']} | {job['layout']}",fill=(15,15,15))
        thumb=src.copy();thumb.thumbnail((445,257))
        td=ImageDraw.Draw(thumb)
        sx,sy=thumb.width/src.width,thumb.height/src.height
        def rect(box,color):
            td.rectangle(tuple(round(a*(sx if k%2==0 else sy)) for k,a in enumerate(box)),outline=color,width=2)
        rect(views[i],(255,140,0)); rect(job["viewport"],(30,160,255))
        if job["bbox"] is not None: rect(job["bbox"],(15,220,80))
        canvas.paste(thumb,(12,y+25))
        draw.text((12,y+285),"Orange: baseline | Blue: adaptive | Green: reference",fill=(30,30,30))
        for image,x in ((bb,475),(aa,700)):
            image.thumbnail((210,280)); canvas.paste(image,(x,y+20))
        draw.line((0,y+row_h-1,930,y+row_h-1),fill=(195,195,195))
    canvas.save(out)
    return dict(sample_count=len(samples),samples=samples,
                scope="decoded adaptive output vs reconstructed RGB render on selected frames; lossy encode expected",
                visual_quality_verified=False,manual_review_required=True,
                baseline_pixel_replay_verified=False,contact_sheet=Path(out).name)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path,default=ROOT/"inputs")
    p.add_argument("--source",type=Path,default=Path("input/test2.mp4"))
    p.add_argument("--adaptive",type=Path,default=Path("output/benchmarks/adaptive_rendering/adaptive_diagnostic.mp4"))
    p.add_argument("--baseline",type=Path,default=Path("output/benchmarks/baseline_instrumented/baseline_final.mp4"))
    p.add_argument("--directory",type=Path,required=True)
    p.add_argument("--metadata-only",action="store_true",help="Compute geometry but do not claim actual media verification")
    a=p.parse_args(); require(not a.directory.exists(),"Choose a new output directory")
    report,plan,rows,views,policy,audit,paths=evaluate_metadata(a.inputs)
    a.directory.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=a.directory.parent) as tmp:
        build=Path(tmp)/"evaluation"; build.mkdir()
        if not a.metadata_only:
            report["provenance"]=verify_media(a.source,a.adaptive,a.baseline,plan,audit,report["provenance"])
            report["media_review"]=media_review(a.source,a.adaptive,a.baseline,plan,views,policy,
                  report["layout_transitions"]["review_frame_ids"],build/"visual_review.jpg")
            verify_unchanged(a.source,a.adaptive,a.baseline,report["provenance"])
            report["local_media_evaluation_passed"]=True
        else:
            report["media_review"]=dict(status="metadata_only",visual_quality_verified=False)
        require(all(sha256(path)==report["provenance"]["input_sha256"][k] for k,path in paths.items()),"Input report changed")
        (build/"quality_report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
        with (build/"matched_frame_metrics.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        require(not a.directory.exists(),"Output directory already exists")
        os.rename(build,a.directory)
    matched=report["baseline_comparison"]["matched"]
    print(json.dumps(dict(phase=report["phase"],geometry_evaluation_passed=True,
        local_media_evaluation_passed=report["local_media_evaluation_passed"],
        matched_frames=matched["matched_frames"],baseline_visibility_pct=matched["baseline"]["mean_pct"],
        adaptive_visibility_pct=matched["adaptive"]["mean_pct"],difference_pp=matched["mean_difference_pp"],
        layout_switches=report["layout_transitions"]["layout_switches"],report=str(a.directory/"quality_report.json")),indent=2))
if __name__=="__main__": main()
