"""Phase 128: deterministic source-bound two-person layouts and full-source fit."""
from fractions import Fraction
from collections import Counter,defaultdict
from itertools import groupby
from math import gcd,isfinite
from .crop_first import crop_first_plan,validate_crop_first
from .review_selection import validate_review_plan
from .planning import adaptive_plan,validate_plan,constrained_view,area
from .policy_geometry_validator import box,visibility,require
from .formats import validate_output_size,crop_size

COMPOSITIONS=("single","group","split","fit_blur","fit_black")
EFFECTS=("none","box_blur","sam_blur")

def panel_sizes(size):
    w,h=validate_output_size(size)
    return [(w//2,h),(w-w//2,h)] if w>=h else [(w,h//2),(w,h-h//2)]

def exact_size(w,h,target):
    a,b=target;d=gcd(a,b);a//=d;b//=d;k=min(w//a,h//b)
    return (a*k,b*k) if k else None

def envelope(boxes):
    return [min(b[0] for b in boxes),min(b[1] for b in boxes),
            max(b[2] for b in boxes),max(b[3] for b in boxes)]

def viable(b,sz,threshold):
    return sz is not None and min(sz[0],b[2]-b[0])*min(sz[1],b[3]-b[1])>=Fraction(str(threshold))*area(b)

def choose_two(rows,w,h):
    ds=defaultdict(list)
    for r in rows:
        for d in r["detections"]:ds[d["track_id"]].append(d)
    score=lambda k:(.6*len(ds[k])/len(rows)+.25*sum(area(d["bbox"])/(w*h) for d in ds[k])/len(ds[k])+.15*sum(d["confidence"] for d in ds[k])/len(ds[k]),-k)
    ranked=sorted(ds,key=score,reverse=True)[:2]
    # Stable spatial panel order throughout the scene, not re-sorted each frame.
    return sorted(ranked,key=lambda k:(sum((d["bbox"][0]+d["bbox"][2])/2 for d in ds[k])/len(ds[k]),k))

def build_plan(cache,threshold,alpha,min_run,partial,fallback,layout,overrides,output_size,composition="single",effect="none"):
    require(type(threshold) in (int,float) and isfinite(threshold) and 0<threshold<=1 and
            type(alpha) in (int,float) and isfinite(alpha) and 0<alpha<=1 and
            type(min_run) is int and min_run>=1 and type(partial) is bool and type(fallback) is bool and
            (partial or threshold==1) and layout in ("mixed","scene_hold","crop_first"),"Invalid layout policy")
    size=validate_output_size(output_size)
    require(composition in COMPOSITIONS and effect in EFFECTS,"Unsupported layout or effect")
    require(effect=="none" or (composition in ("single","group") and not fallback),"Foreground blur requires crop-only single/group layout")
    if layout=="crop_first":
        require(composition=="single" and effect=="none" and not fallback and min_run==1 and partial==(threshold<1),
                "Crop-first requires single-subject crop, no effect or fallback and minimum crop interval 1")
        return crop_first_plan(cache,threshold,alpha,overrides,size)
    if composition=="single":
        p=adaptive_plan(cache,threshold,alpha,min_run,partial,fallback,layout,overrides,output_size=size)
        p.update(composition=composition,effect=effect)
        return p
    require(overrides is None,"Multi-subject or fit layout cannot use single-subject overrides")
    w,h=cache["width"],cache["height"];jobs=[];selected={}
    panels=panel_sizes(size);panel_crops=[exact_size(w,h,p) for p in panels]
    group_size=crop_size(w,h,size)
    for sid,iterator in groupby(cache["frames"],key=lambda r:r["scene_id"]):
        rows=list(iterator)
        ids=[] if composition.startswith("fit_") else choose_two(rows,w,h)
        selected[str(sid)]=ids
        base=[]
        for row in rows:
            byid={d["track_id"]:d["bbox"] for d in row["detections"]}
            boxes=[byid.get(i) for i in ids]
            good=len(boxes)==2 and all(b is not None for b in boxes)
            if good:
                if composition=="group":good=viable(envelope(boxes),group_size,1)
                else:good=all(viable(b,sz,threshold) for b,sz in zip(boxes,panel_crops))
            base.append((row,boxes,good))
        flags=[False]*len(base);i=0
        while i<len(base):
            j=i+1
            while j<len(base) and base[j][2]==base[i][2]:j+=1
            if base[i][2] and j-i>=min_run:flags[i:j]=[True]*(j-i)
            i=j
        if layout=="scene_hold" and fallback and not all(flags):flags=[False]*len(base)
        prev=[None,None]
        for (row,boxes,_),keep in zip(base,flags):
            job=dict(frame_id=row["frame_id"],scene_id=sid,selected_track_ids=ids,subject_boxes=boxes,
                     layout="abstain",viewport=None,tiles=None,visibility=None)
            if composition.startswith("fit_") or (not keep and fallback):
                job.update(layout="fit_with_black" if composition=="fit_black" else "fit_with_blur",
                           viewport=[0,0,w,h]);prev=[None,None]
            elif keep and composition=="group":
                vp,prev[0]=constrained_view(envelope(boxes),*group_size,w,h,1,prev[0],alpha)
                job.update(layout="group_crop",viewport=vp,visibility=[float(visibility(b,vp)) for b in boxes])
            elif keep and composition=="split":
                tiles=[]
                for q,(b,sz,panel) in enumerate(zip(boxes,panel_crops,panels)):
                    vp,prev[q]=constrained_view(b,*sz,w,h,threshold,prev[q],alpha)
                    tiles.append({"viewport":vp,"size":list(panel),"visibility":float(visibility(b,vp))})
                job.update(layout="split_screen",tiles=tiles,visibility=[t["visibility"] for t in tiles])
            else:prev=[None,None]
            jobs.append(job)
    return dict(method="advanced",composition=composition,effect=effect,output_size=list(size),threshold=threshold,
                alpha=alpha,min_run=min_run,allow_partial=partial,allow_fallback=fallback,layout_policy=layout,
                selected_tracks=selected,frames=jobs)

def validate_any_plan(cache,plan):
    comp=plan.get("composition","single");effect=plan.get("effect","none")
    require(comp in COMPOSITIONS and effect in EFFECTS,"Unknown plan configuration")
    require(effect=="none" or (comp in ("single","group") and not plan.get("allow_fallback")),"Unauthorized foreground blur combination")
    if plan.get("method")=="review_crop" or plan.get("layout_policy")=="review_crop":
        return validate_review_plan(cache,plan)
    if plan.get("method")=="crop_first" or plan.get("layout_policy")=="crop_first":
        return validate_crop_first(cache,plan)
    if comp=="single":
        counts=validate_plan(cache,plan)
        require(effect=="none" or set(counts)<= {"single_subject","abstain"},"Effect cannot silently fall back")
        return counts
    size=(cache["width"],cache["height"]);ow,oh=validate_output_size(plan["output_size"])
    require(plan["method"]=="advanced" and len(plan["frames"])==cache["total_frames"],"Invalid advanced timeline")
    require(type(plan["allow_partial"]) is bool and type(plan["allow_fallback"]) is bool and
            type(plan["threshold"]) in (int,float) and isfinite(plan["threshold"]) and 0<plan["threshold"]<=1 and
            (plan["allow_partial"] or plan["threshold"]==1),"Invalid advanced policy")
    # Re-derive source-bound group selection; frame-level checks independently verify every viewport.
    expected={}
    for sid,rows in groupby(cache["frames"],key=lambda r:r["scene_id"]):
        rows=list(rows);expected[str(sid)]=[] if comp.startswith("fit_") else choose_two(rows,*size)
    require(expected==plan["selected_tracks"],"Advanced selected tracks mismatch")
    for job,row in zip(plan["frames"],cache["frames"]):
        require((job["frame_id"],job["scene_id"])==(row["frame_id"],row["scene_id"]),"Advanced timeline mismatch")
        ids=expected[str(row["scene_id"])]
        byid={d["track_id"]:d["bbox"] for d in row["detections"]}
        bs=[byid.get(i) for i in ids]
        require(ids==job["selected_track_ids"] and bs==job["subject_boxes"],"Advanced subject evidence mismatch")
        mode=job["layout"]
        if mode=="abstain":
            require(not plan["allow_fallback"] and job["viewport"] is None and job["tiles"] is None,"Invalid abstention")
        elif mode in ("fit_with_blur","fit_with_black"):
            require((comp=="fit_blur" and mode=="fit_with_blur") or (comp=="fit_black" and mode=="fit_with_black") or
                    (comp in ("group","split") and plan["allow_fallback"] and mode=="fit_with_blur"),"Unauthorized fit")
            require(job["viewport"]==[0,0,*size] and job["tiles"] is None,"Fit must retain complete source")
        elif mode=="group_crop":
            require(comp=="group" and len(bs)==2 and all(b is not None for b in bs),"Group geometry absent")
            vp=box(job["viewport"],size,"group viewport")
            require((vp[2]-vp[0],vp[3]-vp[1])==crop_size(*size,(ow,oh)),"Group ratio mismatch")
            require(all(visibility(b,vp)==1 for b in bs) and job["visibility"]==[1.0,1.0],"Group must fully contain both boxes")
        elif mode=="split_screen":
            require(comp=="split" and len(bs)==2 and all(b is not None for b in bs),"Split geometry absent")
            expected_sizes=panel_sizes((ow,oh));tiles=job["tiles"]
            require(len(tiles)==2 and job["viewport"] is None,"Split requires two tiles")
            fractions=[]
            for b,t,panel in zip(bs,tiles,expected_sizes):
                vp=box(t["viewport"],size,"tile viewport")
                require(t["size"]==list(panel) and (vp[2]-vp[0],vp[3]-vp[1])==exact_size(*size,panel),"Split tile dimensions mismatch")
                f=visibility(b,vp)
                require(f>=Fraction(str(plan["threshold"])) and float(f)==t["visibility"],"Split visibility mismatch")
                require(plan["allow_partial"] or f==1,"Split partial visibility unauthorized")
                fractions.append(float(f))
            require(fractions==job["visibility"],"Split claimed visibility mismatch")
        else:raise ValueError("Unsupported advanced layout")
    return dict(Counter(j["layout"] for j in plan["frames"]))
