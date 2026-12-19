"""Human-confirmed scene references; no identity inference across scene cuts."""
from bisect import bisect_left,bisect_right
from collections import Counter
from fractions import Fraction
from itertools import groupby
from math import isfinite
from .planning import area,constrained_view
from .formats import validate_output_size,crop_size
from .policy_geometry_validator import require,box,visibility

def scene_summary(cache):
    """Expose every scene, including scenes with zero tracked persons."""
    result=[]
    for sid,group in groupby(cache["frames"],key=lambda r:r["scene_id"]):
        rows=list(group)
        middle=(rows[0]["frame_id"]+rows[-1]["frame_id"])/2
        # Start near the middle on a frame with tracked people when possible.
        preview=min(rows,key=lambda r:(not bool(r["detections"]),abs(r["frame_id"]-middle)))
        result.append(dict(scene_id=sid,start=rows[0]["frame_id"],end=rows[-1]["frame_id"],
                           preview_frame=preview["frame_id"],tracked_frames=sum(bool(r["detections"]) for r in rows),
                           track_ids=sorted({d["track_id"] for r in rows for d in r["detections"]})))
    return result

def canonical_anchors(cache,anchors):
    """Bind all selections to real frames and, for detector anchors, real track IDs."""
    n=cache["total_frames"];size=(cache["width"],cache["height"])
    require(isinstance(anchors,list) and 0<len(anchors)<=n,"Select at least one target frame; one anchor per frame is allowed.")
    result=[];seen=set()
    for a in anchors:
        require(isinstance(a,dict),"Invalid target anchor.")
        kind=a.get("kind")
        require(kind in ("track","manual"),"Unknown anchor type.")
        require(set(a)==({"scene_id","frame_id","kind","track_id"} if kind=="track" else {"scene_id","frame_id","kind","bbox"}),"Invalid anchor fields.")
        fid=a["frame_id"];sid=a["scene_id"]
        require(type(fid) is int and 0<=fid<n and fid not in seen,"Duplicate or invalid anchor frame.")
        row=cache["frames"][fid]
        require(type(sid) is int and row["scene_id"]==sid,"Anchor is not in the specified scene.")
        seen.add(fid)
        if kind=="track":
            tid=a["track_id"]
            require(type(tid) is int and any(d["track_id"]==tid for d in row["detections"]),
                    f"Scene {sid}, frame {fid}: selected track was not detected in this frame.")
            result.append(dict(a))
        else:
            b=list(box(a["bbox"],size,"manual target box"))
            require(b[2]-b[0]>=2 and b[3]-b[1]>=2,"Manual target box is too small.")
            result.append(dict(a,bbox=b))
    return sorted(result,key=lambda a:a["frame_id"])

def review_plan(cache,anchors,threshold,alpha,output_size):
    """Use explicitly selected track segments and independently labeled manual keyframes."""
    require(type(threshold) in (int,float) and isfinite(threshold) and 0<threshold<=1
            and type(alpha) in (int,float) and isfinite(alpha) and 0<alpha<=1,"Invalid crop settings.")
    size=validate_output_size(output_size);w,h=cache["width"],cache["height"]
    dims=crop_size(w,h,size);require(dims is not None,"Exact aspect ratio cannot fit inside source.")
    cw,ch=dims;requested=Fraction(str(threshold))
    max_gap=min(15,max(1,int(float(Fraction(cache["fps"]))*0.5)))
    anchors=canonical_anchors(cache,anchors);byframe={a["frame_id"]:a for a in anchors}
    jobs=[];segments={}
    for sid,group in groupby(cache["frames"],key=lambda r:r["scene_id"]):
        rows=list(group);start=rows[0]["frame_id"];end=rows[-1]["frame_id"]
        own=[a for a in anchors if a["scene_id"]==sid]
        require(own,f"Scene {sid}: select the target person or draw a manual box.")
        track_anchors=[a for a in own if a["kind"]=="track"]
        times=[a["frame_id"] for a in track_anchors]
        # Earlier frames use the first confirmed ID. Later confirmations switch at their exact frame.
        segments[str(sid)]=[dict(from_frame=start if i==0 else a["frame_id"],
                                anchor_frame=a["frame_id"],track_id=a["track_id"])
                            for i,a in enumerate(track_anchors)]
        evidence=[]
        for row in rows:
            fid=row["frame_id"];a=byframe.get(fid)
            tid=track_anchors[max(0,bisect_right(times,fid)-1)]["track_id"] if times else None
            detected=next((d["bbox"] for d in row["detections"] if d["track_id"]==tid),None)
            if a and a["kind"]=="manual":
                evidence.append((a["bbox"],"manual_anchor",None))
            elif detected is not None:
                evidence.append((detected,"detected",tid))
            else:
                evidence.append((None,None,tid))
        known=[i for i,(b,_,_) in enumerate(evidence) if b is not None]
        require(known,f"Scene {sid}: no usable target geometry.")
        prev=None
        for i,(b,reason,tid) in enumerate(evidence):
            fid=rows[i]["frame_id"]
            if b is None:
                j=bisect_left(known,i);left=known[j-1] if j else None;right=known[j] if j<len(known) else None
                first=0 if left is None else left+1;last=len(rows)-1 if right is None else right-1
                gap=last-first+1
                require(gap<=max_gap,f"Scene {sid}: frames {start+first}–{start+last} have no target geometry ({gap} frames; limit {max_gap}). Add a target box or confirm a new track near frame {start+(first+last)//2}, then try again.")
                if left is None or right is None:
                    b=list(evidence[right if left is None else left][0]);reason="edge_hold"
                else:
                    t=Fraction(i-left,right-left)
                    b=[round(a+(z-a)*t) for a,z in zip(evidence[left][0],evidence[right][0])];reason="interpolated"
            box(b,(w,h),"review geometry")
            possible=Fraction(min(cw,b[2]-b[0])*min(ch,b[3]-b[1]),area(b))
            if requested==1:
                require(reason=="detected" and possible==1,f"Scene {sid}, frame {fid}: strict detected full coverage cannot be verified.")
            vp,prev=constrained_view(b,cw,ch,w,h,min(requested,possible),prev,alpha)
            measured=float(visibility(b,vp))
            jobs.append(dict(frame_id=fid,scene_id=sid,layout="single_subject",viewport=vp,
                             selected_track_id=tid,bbox=b if reason=="detected" else None,
                             manual_bbox=b if reason=="manual_anchor" else None,
                             estimated_bbox=b if reason in ("interpolated","edge_hold") else None,
                             reason=reason,visibility=measured if reason=="detected" else None,
                             reviewed_or_estimated_visibility=measured if reason!="detected" else None,
                             below_requested_coverage=possible<requested))
    reasons=Counter(j["reason"] for j in jobs)
    summary=dict(detected_frames=reasons["detected"],manual_anchor_frames=reasons["manual_anchor"],
                 interpolated_frames=reasons["interpolated"],edge_hold_frames=reasons["edge_hold"],
                 detected_below_requested_coverage=sum(j["reason"]=="detected" and j["below_requested_coverage"] for j in jobs),
                 reviewed_or_estimated_below_requested_coverage=sum(j["reason"]!="detected" and j["below_requested_coverage"] for j in jobs),
                 maximum_gap_frames=max_gap,scene_count=len(segments),user_confirmed=True,identity_verified=False)
    return dict(method="review_crop",composition="single",effect="none",output_size=list(size),threshold=threshold,
                alpha=alpha,min_run=1,allow_partial=threshold<1,allow_fallback=False,layout_policy="review_crop",
                source_sha256=cache["source_sha256"],anchors=anchors,selected_tracks=segments,crop_tracking_summary=summary,frames=jobs)

def validate_review_plan(cache,plan):
    expected=review_plan(cache,plan["anchors"],plan["threshold"],plan["alpha"],plan["output_size"])
    require(plan==expected and len(plan["frames"])==cache["total_frames"],"Review crop plan or evidence mismatch.")
    size=(cache["width"],cache["height"]);cw,ch=crop_size(*size,plan["output_size"])
    for j,row in zip(plan["frames"],cache["frames"]):
        require((j["frame_id"],j["scene_id"])==(row["frame_id"],row["scene_id"]),"Review frame/scene mismatch.")
        vp=box(j["viewport"],size,"review viewport")
        require((vp[2]-vp[0],vp[3]-vp[1])==(cw,ch) and j["layout"]=="single_subject","Review crop geometry mismatch.")
        if j["reason"]=="detected":
            require(any(d["track_id"]==j["selected_track_id"] and d["bbox"]==j["bbox"] for d in row["detections"]),"Unbound detection.")
            require(float(visibility(j["bbox"],vp))==j["visibility"],"Measured visibility mismatch.")
        else:
            require(j["bbox"] is None and j["visibility"] is None,"Manual or estimated geometry was misreported as detection.")
    return {"single_subject":len(plan["frames"])}
