"""Paired geometry metrics with explicit denominators, crop/fit and abstentions separated."""
from collections import Counter
from fractions import Fraction
from statistics import mean,median
from math import isfinite
from ..phase_123.policy_geometry_validator import require,visibility
from ..phase_123.planning import center,validate_plan

def avg(v): return mean(v) if v else None

def metrics(cache,plan,refs):
    counts=validate_plan(cache,plan);jobs=plan["frames"];n=len(jobs)
    scored={}; crop_scored={}; fit_scored={}; size_occupancy={}
    # Use the SAME fixed reference for every method. Full-source fit has geometric coverage=1
    # if a reference exists, but generally much smaller foreground occupancy.
    for j in jobs:
        i=j["frame_id"]; b=refs.get(i)
        if b is None or j["viewport"] is None: continue
        vp=j["viewport"]; fraction=float(visibility(b,vp));scored[i]=fraction
        if j["layout"]=="single_subject": crop_scored[i]=fraction
        else: fit_scored[i]=fraction
        ow,oh=1080,1920; x,y,r,d=vp
        x_overlap=max(0,min(r,b[2])-max(x,b[0]));y_overlap=max(0,min(d,b[3])-max(y,b[1]))
        if j["layout"]=="fit_with_blur":
            scale=min(ow/cache["width"],oh/cache["height"]);occupancy=x_overlap*y_overlap*scale**2/(ow*oh)
        else: occupancy=x_overlap*y_overlap/((r-x)*(d-y))
        size_occupancy[i]=occupancy
    pairs={};triples={}
    for a,b in zip(jobs,jobs[1:]):
        if a["scene_id"]==b["scene_id"] and a["layout"]==b["layout"]=="single_subject":
            pairs[b["frame_id"]]=center(b["viewport"])[0]-center(a["viewport"])[0]
    for i,x in pairs.items():
        if i-1 in pairs: triples[i]=abs(x-pairs[i-1])
    switches=sum(a["scene_id"]==b["scene_id"] and a["layout"]!=b["layout"]
                 for a,b in zip(jobs,jobs[1:]))
    return dict(total_frames=n,renderable_frames=n-counts.get("abstain",0),layout_counts=counts,
                reference_frames=len(refs),reference_scored_frames=len(scored),
                reference_coverage_on_rendered_mean=avg(list(scored.values())),
                reference_coverage_crop_mean=avg(list(crop_scored.values())),crop_scored_frames=len(crop_scored),
                fit_scored_frames=len(fit_scored),reference_coverage_fit_mean=avg(list(fit_scored.values())),
                mean_reference_occupancy_fraction=avg(list(size_occupancy.values())),within_scene_layout_switches=switches,
                crop_motion_pairs=len(pairs),mean_crop_displacement_px=avg([abs(x) for x in pairs.values()]),
                crop_acceleration_triples=len(triples),mean_absolute_acceleration_px_s2=(
                   avg(list(triples.values()))*float(Fraction(cache["fps"]))**2 if triples else None)),scored,pairs,triples,crop_scored,size_occupancy

def compare(metrics_a,metrics_b):
    ma,sa,pa,ta,ca,oa=metrics_a; mb,sb,pb,tb,cb,ob=metrics_b
    ids=sorted(set(sa)&set(sb)); pairs=sorted(set(pa)&set(pb));triples=sorted(set(ta)&set(tb))
    diff=[100*(sb[i]-sa[i]) for i in ids]
    crop_ids=sorted(set(ca)&set(cb))
    return dict(common_reference_frames=len(ids),baseline_mean_pct=100*mean([sa[i] for i in ids]) if ids else None,
             candidate_mean_pct=100*mean([sb[i] for i in ids]) if ids else None,mean_difference_pp=avg(diff),
             median_difference_pp=median(diff) if diff else None,
             improvements_over_1pp=sum(d>1 for d in diff),declines_over_1pp=sum(d<-1 for d in diff),
             within_1pp=sum(abs(d)<=1 for d in diff),
             common_crop_reference_frames=len(crop_ids),
             baseline_crop_only_mean_pct=100*mean([ca[i] for i in crop_ids]) if crop_ids else None,
             candidate_crop_only_mean_pct=100*mean([cb[i] for i in crop_ids]) if crop_ids else None,
             baseline_matched_reference_occupancy_pct=100*mean([oa[i] for i in ids]) if ids else None,
             candidate_matched_reference_occupancy_pct=100*mean([ob[i] for i in ids]) if ids else None,
             common_crop_motion_pairs=len(pairs),baseline_motion_px=avg([abs(pa[i]) for i in pairs]),
             candidate_motion_px=avg([abs(pb[i]) for i in pairs]),
             common_acceleration_triples=len(triples),baseline_acceleration_px_frame2=avg([ta[i] for i in triples]),
             candidate_acceleration_px_frame2=avg([tb[i] for i in triples]))

def aggregate(records):
    """Macro-average per video, never pool human and tracker-derived reference cohorts."""
    groups={}
    for r in records:
        if r.get("status")!="completed":continue
        cohort=r["reference_type"]; detector=r["detector"]["name"]
        for name,m in r["variants"].items():
            if name=="baseline":continue
            groups.setdefault((cohort,detector,name),[]).append((r,m))
    out=[]
    for (cohort,detector,name),rows in sorted(groups.items()):
        def field(k):
            values=[m["paired_vs_baseline"][k] for _,m in rows if m["paired_vs_baseline"][k] is not None]
            return dict(video_count=len(values),macro_mean=avg(values))
        out.append(dict(reference_type=cohort,detector=detector,variant=name,videos=len(rows),
            common_reference_frames=sum(m["paired_vs_baseline"]["common_reference_frames"] for _,m in rows),
            mean_difference_pp=field("mean_difference_pp"),
            candidate_visibility_pct=field("candidate_mean_pct"),baseline_visibility_pct=field("baseline_mean_pct"),
            candidate_motion_px=field("candidate_motion_px"),baseline_motion_px=field("baseline_motion_px"),
            candidate_crop_only_mean_pct=field("candidate_crop_only_mean_pct"),baseline_crop_only_mean_pct=field("baseline_crop_only_mean_pct"),
            candidate_matched_reference_occupancy_pct=field("candidate_matched_reference_occupancy_pct"),baseline_matched_reference_occupancy_pct=field("baseline_matched_reference_occupancy_pct"),
            crop_fraction_macro=avg([m["metrics"]["layout_counts"].get("single_subject",0)/m["metrics"]["total_frames"] for _,m in rows]),
            renderable_fraction_macro=avg([m["metrics"]["renderable_frames"]/m["metrics"]["total_frames"] for _,m in rows]),
            mean_within_scene_switches=avg([m["metrics"]["within_scene_layout_switches"] for _,m in rows])))
    return out
