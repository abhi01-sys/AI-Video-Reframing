"""121.3.1.3.6.3: Quantify layout changes and produce optional visual-review samples."""
from policy_geometry_validator import require
from math import hypot

def composition(job,source_size,output_size):
    x,y,r,b=job["viewport"]; ow,oh=output_size
    if job["layout"]=="fit_with_blur": scale=min(ow/source_size[0],oh/source_size[1])
    else: scale=ow/(r-x)
    return ((x+r)/2,(y+b)/2),scale

def transitions(plan,fps):
    jobs=plan["frames"]; switches=[]; cuts=[]; runs=plan["segments"]
    for a,b in zip(jobs,jobs[1:]):
        require(b["frame_id"]==a["frame_id"]+1,"Timeline discontinuity")
        if a["scene_id"]!=b["scene_id"]:
            cuts.append(b["frame_id"])
        if a["layout"]!=b["layout"]:
            ac,asc=composition(a,plan["source_size"],plan["output_size"])
            bc,bsc=composition(b,plan["source_size"],plan["output_size"])
            switches.append(dict(frame_before=a["frame_id"],frame_after=b["frame_id"],
                                 time_seconds=b["frame_id"]/fps,from_layout=a["layout"],to_layout=b["layout"],
                                 across_scene_cut=a["scene_id"]!=b["scene_id"],
                                 viewport_center_jump_source_px=hypot(bc[0]-ac[0],bc[1]-ac[1]),
                                 foreground_scale_before=asc,foreground_scale_after=bsc,
                                 foreground_scale_ratio_after_before=bsc/asc))
    ids={0,len(jobs)-1}
    for s in switches:
        ids.update(i for i in range(s["frame_after"]-2,s["frame_after"]+2) if 0<=i<len(jobs))
    for s in runs:
        ids.add((s["start_frame"]+s["end_frame_exclusive"]-1)//2)
    return dict(phase="121.3.1.3.6.3",layout_switches=len(switches),
                within_scene_layout_switches=sum(not s["across_scene_cut"] for s in switches),
                scene_cuts=len(cuts),scene_cut_frame_ids=cuts,switches=switches,
                segments=runs,review_frame_ids=sorted(ids),
                visual_quality_verified=False,manual_review_required=True)
