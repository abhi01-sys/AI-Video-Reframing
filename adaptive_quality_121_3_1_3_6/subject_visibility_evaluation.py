"""121.3.1.3.6.1: Evaluate geometric reference-box visibility, not semantic recall."""
from collections import Counter
from statistics import mean
from math import isfinite
from policy_geometry_validator import visibility, box, require

def quantile(values, p):
    if not values: return None
    ordered=sorted(values)
    k=(len(ordered)-1)*p
    lo=int(k); hi=min(lo+1,len(ordered)-1)
    return ordered[lo]+(ordered[hi]-ordered[lo])*(k-lo)

def summarize(values, total=None):
    values=list(values)
    require(all(isfinite(v) and 0<=v<=1 for v in values),"Invalid visibility")
    n=len(values)
    return dict(samples=n,total_frames=total,coverage_pct=100*n/total if total else None,
                mean_pct=100*mean(values) if n else None,
                min_pct=100*min(values) if n else None,
                p05_pct=100*quantile(values,.05) if n else None,
                at_least_65_pct=100*sum(v>=.65 for v in values)/n if n else None,
                at_least_85_pct=100*sum(v>=.85 for v in values)/n if n else None,
                fully_contained_pct=100*sum(v==1 for v in values)/n if n else None)

def evaluate(plan, feasibility):
    require(feasibility["total_frames"]==plan["total_frames"] and
            feasibility["source_resolution"]==plan["source_size"],"Feasibility shape mismatch")
    f=feasibility["frame_metrics"]
    require([r["frame_id"] for r in f]==list(range(plan["total_frames"])),"Feasibility frame ID mismatch")
    per_frame=[]; fallback_reasons=Counter(); missing=0; known_fallback=0
    for job,r in zip(plan["frames"],f):
        require(job["scene_id"]==r["scene_id"],"Feasibility scene mismatch")
        geom=r["status"]!="missing_geometry"; missing+=int(not geom)
        if job["decision"]=="crop_candidate":
            require(geom,"Crop contradicts missing feasibility geometry")
            x,y,rr,b=box(job["bbox"],plan["source_size"])
            require((rr-x,b-y)==(r["width"],r["height"]),"Reference bbox size mismatch")
            score=float(visibility(job["bbox"],job["viewport"]))
            per_frame.append(dict(frame_id=job["frame_id"],scene_id=job["scene_id"],
                                  reference_subject_id=r["subject_id"],reference_bbox=job["bbox"],
                                  adaptive_visibility=score))
        elif job["decision"]=="fallback_candidate":
            fallback_reasons[job["reason"]]+=1
            known_fallback+=int(geom)
        else: require(False,"Unexpected abstention in completed diagnostic")
    vals=[x["adaptive_visibility"] for x in per_frame]
    require(all(v>=plan["threshold"] for v in vals),"Policy visibility threshold violated")
    scenes=[]
    for sid in sorted({j["scene_id"] for j in plan["frames"]}):
        rows=[x for x in per_frame if x["scene_id"]==sid]
        total=sum(j["scene_id"]==sid for j in plan["frames"])
        scenes.append(dict(scene_id=sid,**summarize([x["adaptive_visibility"] for x in rows],total)))
    return dict(phase="121.3.1.3.6.1",metric="intersection_area/reference_bbox_area",
                reference_type="upstream selected-subject bounding boxes; not human ground truth",
                crops=summarize(vals,plan["total_frames"]),scenes=scenes,
                fallback_frames=sum(fallback_reasons.values()),fallback_reasons=dict(fallback_reasons),
                fallback_known_dimensions_without_bbox_coordinates=known_fallback,
                missing_geometry_frames=missing, fallback_visibility_not_scored=True,
                fallback_full_source_foreground=True, rows=per_frame)
