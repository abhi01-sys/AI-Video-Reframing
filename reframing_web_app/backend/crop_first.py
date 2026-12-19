"""Opt-in, crop-only scene tracking with bounded geometry recovery."""
from collections import Counter
from fractions import Fraction
from itertools import groupby
from bisect import bisect_left
from math import isfinite
from .planning import scene_primary, selected_boxes, constrained_view, area
from .formats import validate_output_size, crop_size
from .policy_geometry_validator import box, require, visibility

def crop_first_plan(cache, threshold, alpha, overrides, output_size):
    require(type(threshold) in (int,float) and isfinite(threshold) and 0<threshold<=1
            and type(alpha) in (int,float) and isfinite(alpha) and 0<alpha<=1,
            "Invalid crop-first settings")
    size=validate_output_size(output_size)
    w,h=cache["width"],cache["height"]
    dims=crop_size(w,h,size)
    require(dims is not None,"Exact aspect-ratio crop unavailable")
    cw,ch=dims
    max_gap=min(15,max(1,int(float(Fraction(cache["fps"]))*0.5)))
    requested=Fraction(str(threshold))
    primary=scene_primary(cache,overrides)
    selected=selected_boxes(cache,primary)
    jobs=[]
    for sid,group in groupby(cache["frames"],key=lambda r:r["scene_id"]):
        rows=list(group)
        actual=[selected[r["frame_id"]] for r in rows]
        known=[i for i,b in enumerate(actual) if b is not None]
        require(known,f"Scene {sid}: requested track not detected; cannot generate a truthful crop.")
        prev=None
        for i,(row,observed) in enumerate(zip(rows,actual)):
            reason="detected"
            geom=observed
            if geom is None:
                j=bisect_left(known,i)
                left=known[j-1] if j else None
                right=known[j] if j<len(known) else None
                gap=(right if right is not None else len(rows))-(left if left is not None else -1)-1
                require(gap<=max_gap,f"Scene {sid}, frame {row['frame_id']}: selected track missing for {gap} frames (limit {max_gap}). No blur or other subject substituted.")
                if left is not None and right is not None:
                    t=Fraction(i-left,right-left)
                    geom=[round(a+(b-a)*t) for a,b in zip(actual[left],actual[right])]
                    reason="interpolated"
                else:
                    geom=list(actual[right if left is None else left])
                    reason="edge_hold"
            box(geom,(w,h),"tracking geometry")
            possible=Fraction(min(cw,geom[2]-geom[0])*min(ch,geom[3]-geom[1]),area(geom))
            if requested==1:
                require(possible==1,f"Scene {sid}, frame {row['frame_id']}: strict full coverage impossible in crop-only mode.")
                require(observed is not None,f"Scene {sid}, frame {row['frame_id']}: strict coverage cannot be verified on recovered geometry.")
            effective=min(requested,possible)
            vp,prev=constrained_view(geom,cw,ch,w,h,effective,prev,alpha)
            measured=float(visibility(geom,vp))
            jobs.append(dict(frame_id=row["frame_id"],scene_id=sid,selected_track_id=primary[sid],
                             bbox=observed,estimated_bbox=geom if observed is None else None,
                             reason=reason,visibility=measured if observed is not None else None,
                             estimated_visibility=measured if observed is None else None,
                             below_requested_coverage=possible<requested,viewport=vp,layout="single_subject"))
    summary=dict(detected_frames=sum(j["bbox"] is not None for j in jobs),
                 interpolated_frames=sum(j["reason"]=="interpolated" for j in jobs),
                 edge_hold_frames=sum(j["reason"]=="edge_hold" for j in jobs),
                 detected_below_requested_coverage=sum(j["bbox"] is not None and j["below_requested_coverage"] for j in jobs),
                 estimated_below_requested_coverage=sum(j["bbox"] is None and j["below_requested_coverage"] for j in jobs),
                 maximum_gap_frames=max_gap,identity_verified=False)
    return dict(method="crop_first",composition="single",effect="none",output_size=list(size),
                threshold=threshold,alpha=alpha,min_run=1,allow_partial=threshold<1,
                allow_fallback=False,layout_policy="crop_first",selected_tracks={str(k):v for k,v in primary.items()},
                crop_tracking_summary=summary,frames=jobs)

def validate_crop_first(cache,plan):
    """Reconstruct geometry from source-bound detections; check all derived fields."""
    expected=crop_first_plan(cache,plan["threshold"],plan["alpha"],plan["selected_tracks"],plan["output_size"])
    require(plan==expected and len(plan["frames"])==cache["total_frames"],
            "Crop-first plan or tracking evidence mismatch")
    w,h=cache["width"],cache["height"]
    cw,ch=crop_size(w,h,plan["output_size"])
    for j,row in zip(plan["frames"],cache["frames"]):
        require(j["frame_id"]==row["frame_id"] and j["scene_id"]==row["scene_id"],"Crop-first timeline mismatch")
        vp=box(j["viewport"],(w,h),"crop-first viewport")
        require((vp[2]-vp[0],vp[3]-vp[1])==(cw,ch),"Crop-first aspect-ratio mismatch")
        require(j["layout"]=="single_subject","Unexpected crop-first layout")
        if j["bbox"] is not None:
            require(any(d["track_id"]==j["selected_track_id"] and d["bbox"]==j["bbox"] for d in row["detections"]),
                    "Crop-first bbox lacks detection evidence")
            require(j["visibility"]==float(visibility(j["bbox"],vp)),"Visibility mismatch")
        else:
            require(j["visibility"] is None and j["estimated_bbox"] is not None,"Unverified geometry misreported")
    return dict(Counter(j["layout"] for j in plan["frames"]))
