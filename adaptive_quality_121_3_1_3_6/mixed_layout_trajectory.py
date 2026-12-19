"""121.3.1.3.5.3: Join previous benchmark reports into a complete diagnostic timeline."""
import argparse
from collections import Counter
from itertools import groupby
import json
from pathlib import Path
from math import isfinite
from policy_geometry_validator import (authorize, check_policy, require, validate_frame,
                                        box, visibility, OUTPUT_SIZE, EPS)

def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def check_report(report, phase):
    require(report.get("phase")==phase and report.get("benchmark_passed") is True
            and report.get("production_execution_authorized") is False
            and report.get("rendering_verified") is False, f"Invalid upstream report: {phase}")

def result(report, policy):
    rows=[r for r in report["results"] if r["policy"]==policy.name]
    require(len(rows)==1,"Policy must occur exactly once in report")
    return rows[0]

def index(rows):
    out={}
    for row in rows:
        i=row["frame_id"]
        require(type(i) is int and i>=0 and i not in out,"Duplicate or invalid frame ID")
        out[i]=row
    return out

def build_plan(integration, viewport, trajectory, policy, source_size, alpha=.1):
    check_policy(policy)
    for report, phase in zip((integration,viewport,trajectory),
                             ("121.3.1.3.2","121.3.1.3.3","121.3.1.3.4")):
        check_report(report,phase)
    a,b,c=(result(r,policy) for r in (integration,viewport,trajectory))
    require(a["threshold_pct"] == policy.threshold*100 and b["threshold"]==c["threshold"]==policy.threshold,
            "Policy threshold mismatch")
    total=integration["total_frames"]
    require(type(total) is int and total>0,"Invalid timeline length")
    require(a.get("reference_match") is True,"Policy report reference mismatch")
    ids=index(a["frame_decisions"])
    require(list(ids)==list(range(total)),"Missing, unordered or extra decisions")
    w,h=source_size; cw,ch=viewport["crop_resolution"]
    require(type(cw) is int and type(ch) is int and 0<cw<=w and 0<ch<=h
            and cw*OUTPUT_SIZE[1]==ch*OUTPUT_SIZE[0],"Invalid crop resolution")
    runs=[r for r in c["runs"] if r["alpha"]==alpha]
    require(len(runs)==1 and runs[0]["violations"]==0,"Missing or invalid smoothing run")
    run=runs[0]; v=index(b["frames"]); t=index(run["frames_detail"])
    # Re-evaluate temporal policy independently for each contiguous scene.
    last_scene=0
    for scene, group in groupby(ids.values(),key=lambda r:r["scene_id"]):
        require(type(scene) is int and scene==last_scene+1,"Non-contiguous scene IDs")
        last_scene=scene; rows=list(group)
        eligible=[]
        for row in rows:
            upper=row["visibility_upper_bound"]
            require(upper is None or (type(upper) in (float,int) and isfinite(upper) and 0<=upper<=1),
                    "Invalid visibility upper bound")
            eligible.append(upper is not None and upper>=policy.threshold)
        retained=[False]*len(rows)
        i=0
        while i<len(rows):
            j=i+1
            while j<len(rows) and eligible[j]==eligible[i]: j+=1
            if eligible[i] and j-i>=policy.min_run: retained[i:j]=[True]*(j-i)
            i=j
        for row,e,r in zip(rows,eligible,retained):
            expected="crop_candidate" if r else ("fallback_candidate" if policy.allow_fallback else "abstain")
            reason="retained" if r else ("missing_geometry" if row["visibility_upper_bound"] is None
                    else ("short_interval" if e else "below_threshold"))
            require(row["eligible"] is e and row["retained"] is r and row["decision"]==expected
                    and row["reason"]==reason,"Policy decision or temporal filter mismatch")
    crop_ids={i for i,r in ids.items() if r["decision"]=="crop_candidate"}
    require(crop_ids==set(v)==set(t) and len(crop_ids)==a["retained"]==b["candidates"]==b["passed"]==run["frames"],
            "Crop decisions, viewport and trajectory coverage differ")
    jobs=[]
    for i,row in ids.items():
        sid=row["scene_id"]; decision=row["decision"]
        job=dict(frame_id=i,scene_id=sid,decision=decision,reason=row["reason"],bbox=None,viewport=None,
                 visibility=None,layout="abstain",background_effect="none")
        if decision=="crop_candidate":
            vr,tr=v[i],t[i]
            require(vr["scene_id"]==tr["scene_id"]==sid and vr["passed"] is True,"Scene or viewport validation mismatch")
            subject=box(vr["bbox"],source_size,"subject")
            raw=box(vr["viewport"],source_size,"raw viewport")
            smooth=box(tr["viewport"],source_size,"smoothed viewport")
            for crop,score in ((raw,vr["visibility"]),(smooth,tr["visibility"])):
                x,y,r,e=crop
                require((r-x,e-y)==(cw,ch),"Unexpected crop dimensions")
                actual=float(visibility(subject,crop))
                require(type(score) in (int,float) and isfinite(score) and abs(actual-score)<=EPS,
                        "Upstream geometry score mismatch")
                require(actual+EPS>=policy.threshold and actual<=row["visibility_upper_bound"]+EPS,
                        "Geometry conflicts with eligibility")
            allowed=tr["allowed_x"]
            require(isinstance(allowed,list) and len(allowed)==2 and all(type(n) is int for n in allowed)
                    and 0<=allowed[0]<=smooth[0]<=allowed[1]<=w-cw,"Smoothed crop outside allowed X range")
            job.update(layout="single_subject",bbox=list(subject),viewport=list(smooth),visibility=tr["visibility"])
        elif decision=="fallback_candidate":
            job.update(layout="fit_with_blur",background_effect="blur",viewport=[0,0,w,h])
        validate_frame(job,source_size,policy)
        jobs.append(job)
    counts=dict(Counter(j["decision"] for j in jobs))
    require(counts==a["decision_counts"],"Decision totals disagree")
    transitions=[]
    for key,group in groupby(jobs,key=lambda j:(j["scene_id"],j["layout"])):
        rows=list(group)
        transitions.append(dict(scene_id=key[0],layout=key[1],start_frame=rows[0]["frame_id"],
                                end_frame_exclusive=rows[-1]["frame_id"]+1,frames=len(rows)))
    return dict(phase="121.3.1.3.5.3",policy=policy.name,alpha=alpha,threshold=policy.threshold,
                source_size=list(source_size),output_size=list(OUTPUT_SIZE),total_frames=total,
                decision_counts=counts,complete_renderable=not counts.get("abstain",0),
                segments=transitions,frames=jobs,production_execution_authorized=False,
                rendering_verified=False,source_identity_verified=False)

def add_inputs(p):
    for name in ("integration","viewport","trajectory"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--policy",choices=("strict","balanced","flexible"),default="strict")
    p.add_argument("--allow-partial",action="store_true")
    p.add_argument("--allow-fallback",action="store_true")
    p.add_argument("--alpha",type=float,default=.1)
    p.add_argument("--width",type=int,default=1920)
    p.add_argument("--height",type=int,default=1140)

def plan_from_args(a):
    return build_plan(*(load(getattr(a,k)) for k in ("integration","viewport","trajectory")),
                      authorize(a.policy,allow_partial=a.allow_partial,allow_fallback=a.allow_fallback),
                      (a.width,a.height),a.alpha)

def main():
    p=argparse.ArgumentParser(description=__doc__); add_inputs(p); p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    plan=plan_from_args(a)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf-8") as f: json.dump(plan,f,indent=2,allow_nan=False)
    print({k:v for k,v in plan.items() if k not in ("frames","segments")})
if __name__=="__main__": main()
