"""121.3.1.3.6.2: Matched horizontal motion and acceleration on consecutive crop frames."""
from statistics import mean
from subject_visibility_evaluation import quantile
from policy_geometry_validator import require

def center_x(v): return (v[0]+v[2])/2

def describe(values,scale=1):
    return dict(samples=len(values),mean=mean(values)*scale if values else None,
                p95=quantile(values,.95)*scale if values else None,
                maximum=max(values)*scale if values else None)

def matched_motion(plan, raw_viewports, baseline, fps):
    """Compare identical crop-crop pairs and triples within a single scene."""
    require(fps>0,"Invalid fps")
    crop={j["frame_id"]:j for j in plan["frames"] if j["decision"]=="crop_candidate"}
    raw={r["frame_id"]:r for r in raw_viewports}
    require(set(raw)==set(crop),"Raw/smoothed viewport coverage mismatch")
    columns={
        "baseline":{i:center_x(baseline[i]) for i in crop},
        "adaptive_raw":{i:center_x(raw[i]["viewport"]) for i in crop},
        "adaptive_smoothed":{i:center_x(crop[i]["viewport"]) for i in crop}}
    pairs=[i for i in crop if i-1 in crop and crop[i-1]["scene_id"]==crop[i]["scene_id"]]
    pair_set=set(pairs)
    triples=[i for i in pairs if i-1 in pair_set]
    metrics={}
    for name,c in columns.items():
        signed={i:c[i]-c[i-1] for i in pairs}
        dis=[abs(d) for d in signed.values()]
        accel=[abs(signed[i]-signed[i-1]) for i in triples]
        metrics[name]=dict(displacement_px_per_frame=describe(dis),
                           absolute_velocity_px_per_second=describe(dis,fps),
                           absolute_acceleration_px_per_second_squared=describe(accel,fps**2))
    return dict(phase="121.3.1.3.6.2",metric_scope="same-scene, adjacent adaptive crop frames only; source horizontal pixels",
                pair_count=len(pairs),triple_count=len(triples),pair_frame_ids=pairs,
                triple_frame_ids=triples,metrics=metrics,excludes_scene_cuts_and_layout_switches=True)
