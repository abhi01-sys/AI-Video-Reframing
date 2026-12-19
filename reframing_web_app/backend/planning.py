"""Scene-aware subject priority, constrained EMA and explicitly permitted fallback."""
from collections import defaultdict,Counter
from itertools import groupby
from fractions import Fraction
from math import ceil,isfinite
from .policy_geometry_validator import require,box,visibility
from .formats import DEFAULT_OUTPUT_SIZE, crop_size, validate_output_size

def area(b): return (b[2]-b[0])*(b[3]-b[1])
def center(b): return ((b[0]+b[2])/2,(b[1]+b[3])/2)
def clamp(v,lo,hi): return max(lo,min(hi,v))

def scene_primary(cache,overrides=None):
    """Rank stable, large, confidently detected people; not active-speaker inference."""
    primary={}; total_area=cache["width"]*cache["height"]
    for sid,g in groupby(cache["frames"],key=lambda r:r["scene_id"]):
        rows=list(g); evidence=defaultdict(list)
        for r in rows:
            for d in r["detections"]: evidence[d["track_id"]].append(d)
        scores={}
        for tid,ds in evidence.items():
            scores[tid]=.60*len(ds)/len(rows)+.25*sum(area(x["bbox"])/total_area for x in ds)/len(ds)+.15*sum(x["confidence"] for x in ds)/len(ds)
        if overrides is not None and str(sid) in overrides:
            tid=overrides[str(sid)]; require(type(tid) is int and tid in evidence,"Subject override absent from scene")
        else: tid=max(scores,key=lambda k:(scores[k],-k)) if scores else None
        primary[sid]=tid
    if overrides is not None: require(set(overrides)<=set(map(str,primary)),"Unknown scene override")
    return primary

def selected_boxes(cache,primary):
    return {r["frame_id"]:next((d["bbox"] for d in r["detections"] if d["track_id"]==primary[r["scene_id"]]),None)
            for r in cache["frames"]}

def portrait_size(w,h):
    size=crop_size(w,h); require(size is not None,"Source too small for portrait crop")
    return size

def bounds_for_overlap(lo,hi,window,need,limit):
    # [left,left+window] must intersect [lo,hi] by at least need.
    require(1<=need<=min(hi-lo,window),"Impossible overlap")
    a=max(0,lo+need-window); b=min(limit-window,hi-need)
    require(a<=b,"Empty feasible position interval")
    return a,b

def constrained_view(b,cw,ch,w,h,threshold,previous,alpha):
    sx,sy,sr,sb=b; bw=sr-sx; bh=sb-sy; max_x=min(bw,cw); max_y=min(bh,ch)
    needed=ceil(Fraction(str(threshold))*bw*bh)
    require(max_x*max_y>=needed,"Infeasible crop")
    cx,cy=center(b); target=(cx-cw/2,cy-ch/2)
    proposed=target if previous is None else tuple(alpha*t+(1-alpha)*p for t,p in zip(target,previous))
    yl,yh=bounds_for_overlap(sy,sb,ch,ceil(Fraction(needed,max_x)),h)
    y=clamp(round(proposed[1]),yl,yh)
    yover=max(0,min(y+ch,sb)-max(y,sy))
    xl,xh=bounds_for_overlap(sx,sr,cw,ceil(Fraction(needed,yover)),w)
    x=clamp(round(proposed[0]),xl,xh)
    vp=[x,y,x+cw,y+ch]
    require(visibility(b,vp)>=Fraction(str(threshold)),"Constrained crop violation")
    return vp,(x,y)

def adaptive_plan(cache,threshold=.65,alpha=.1,min_run=15,allow_partial=True,allow_fallback=True,
                  layout_policy="scene_hold",overrides=None,output_size=DEFAULT_OUTPUT_SIZE):
    require(type(threshold) in (int,float) and isfinite(threshold) and 0<threshold<=1
            and type(alpha) in (int,float) and isfinite(alpha) and 0<alpha<=1 and
            type(min_run) is int and min_run>=1,"Invalid policy configuration")
    require(type(allow_partial) is bool and type(allow_fallback) is bool,"Explicit boolean permissions required")
    require(threshold==1 or allow_partial,"Partial cropping requires authorization")
    require(layout_policy in ("mixed","scene_hold"),"Unsupported layout policy")
    w,h=cache["width"],cache["height"]
    output_size=validate_output_size(output_size)
    dimensions=crop_size(w,h,output_size)
    cw,ch=dimensions or (0,0)
    primary=scene_primary(cache,overrides); selected=selected_boxes(cache,primary)
    jobs=[]
    for sid,g in groupby(cache["frames"],key=lambda r:r["scene_id"]):
        rows=list(g)
        elig=[]
        for r in rows:
            b=selected[r["frame_id"]]
            elig.append(b is not None and Fraction(min(cw,b[2]-b[0])*min(ch,b[3]-b[1]),area(b))>=Fraction(str(threshold)))
        retained=[False]*len(rows); i=0
        while i<len(rows):
            j=i+1
            while j<len(rows) and elig[j]==elig[i]: j+=1
            if elig[i] and j-i>=min_run: retained[i:j]=[True]*(j-i)
            i=j
        # Explicit conservative alternative: sacrifice crop coverage to avoid mid-scene layout cuts.
        hold=layout_policy=="scene_hold" and allow_fallback and not all(retained)
        prev=None
        for row,eligible,keep in zip(rows,elig,retained):
            fid=row["frame_id"]; b=selected[fid]
            reason=("missing_geometry" if b is None else ("exact_crop_unavailable" if dimensions is None else "below_threshold" if not eligible else
                    ("short_interval" if not keep else "retained")))
            if hold and keep: reason="scene_hold_transition_guard"
            job=dict(frame_id=fid,scene_id=sid,selected_track_id=primary[sid],bbox=b,
                     reason=reason,visibility=None,viewport=None,layout="abstain")
            if keep and not hold:
                vp,prev=constrained_view(b,cw,ch,w,h,threshold,prev,alpha)
                job.update(layout="single_subject",viewport=vp,visibility=float(visibility(b,vp)))
            elif allow_fallback:
                job.update(layout="fit_with_blur",viewport=[0,0,w,h],visibility=1.0 if b is not None else None);prev=None
            else: prev=None
            jobs.append(job)
    return dict(method="adaptive",output_size=list(output_size),threshold=threshold,alpha=alpha,min_run=min_run,
                allow_partial=allow_partial,allow_fallback=allow_fallback,layout_policy=layout_policy,
                selected_tracks={str(k):v for k,v in primary.items()},frames=jobs)

def baseline_plan(cache,alpha=.25):
    """Replay historical persistent-largest-person baseline using identical cached detections."""
    from fractions import Fraction
    w,h=cache["width"],cache["height"]; fps=float(Fraction(cache["fps"]))
    cw=int(h*9/16); ch=h
    if cw<1 or cw>w: cw,ch=portrait_size(w,h)
    prev=(w/2,h/2); target=None; missing=0; limit=max(1,round(fps)); jobs=[]
    for row in cache["frames"]:
        ds=row["detections"]; match=next((d for d in ds if d["track_id"]==target),None)
        if target is not None:
            if match is None:
                missing+=1
                if missing>=limit: target=None;missing=0
            else: missing=0
        if target is None and ds:
            match=max(ds,key=lambda d:(area(d["bbox"]),-d["track_id"]));target=match["track_id"]
        b=match["bbox"] if match else None
        want=(int((b[0]+b[2])//2),int((b[1]+b[3])//2)) if b else prev
        prev=tuple(alpha*t+(1-alpha)*p for t,p in zip(want,prev))
        x=clamp(int(prev[0]-cw/2),0,w-cw); y=clamp(int(prev[1]-ch/2),0,h-ch)
        vp=[x,y,x+cw,y+ch]
        jobs.append(dict(frame_id=row["frame_id"],scene_id=row["scene_id"],layout="single_subject",viewport=vp,bbox=b,
                         selected_track_id=target,visibility=float(visibility(b,vp)) if b else None))
    return dict(method="baseline_replay",alpha=alpha,frames=jobs)

def validate_plan(cache,plan):
    size=(cache["width"],cache["height"]); jobs=plan["frames"]
    ow,oh=validate_output_size(plan.get("output_size",DEFAULT_OUTPUT_SIZE))
    exact_crop=crop_size(*size,(ow,oh))
    require(len(jobs)==cache["total_frames"],"Invalid plan frame count")
    for job,row in zip(jobs,cache["frames"]):
        require(job["frame_id"]==row["frame_id"] and job["scene_id"]==row["scene_id"],"Plan timeline mismatch")
        if job["bbox"] is not None:
            require(any(d["track_id"]==job["selected_track_id"] and d["bbox"]==job["bbox"] for d in row["detections"]),
                    "Selected subject box absent from source-bound detections")
        mode=job["layout"]
        if mode=="abstain":
            require(plan["method"]=="adaptive" and not plan["allow_fallback"] and job["viewport"] is None and job["visibility"] is None,
                    "Invalid abstained job");continue
        vp=box(job["viewport"],size,"viewport")
        b=box(job["bbox"],size,"subject") if job["bbox"] is not None else None
        if mode=="fit_with_blur":
            require(plan["method"]=="adaptive" and plan["allow_fallback"] and vp==(0,0,*size),"Unauthorized fallback")
        elif mode=="single_subject":
            if plan["method"]=="adaptive":
                require(b is not None and (vp[2]-vp[0],vp[3]-vp[1])==exact_crop and
                        (vp[2]-vp[0])*oh==(vp[3]-vp[1])*ow and
                        visibility(b,vp)>=Fraction(str(plan["threshold"])),"Adaptive crop geometry invalid")
                require(plan["allow_partial"] or visibility(b,vp)==1,"Unauthorized partial crop")
            else: require(plan["method"]=="baseline_replay","Unsupported crop method")
        else: raise ValueError("Invalid layout")
        actual=float(visibility(b,vp)) if b is not None else None
        require(actual==job["visibility"],"Stored visibility mismatch")
    return dict(Counter(j["layout"] for j in jobs))
