"""121.3.1.3.6.4: Compare matched reference boxes; separate unmatched measurements."""
from statistics import mean, median
from math import isfinite
from subject_visibility_evaluation import summarize
from policy_geometry_validator import require, visibility, box

def baseline_windows(records, summary, size, n, fps):
    require(summary["phase"]=="121.1.2" and summary["frames"]==n and summary["source_preserved"] is True,
            "Baseline summary mismatch")
    require(len(records)==n and [r["frame"] for r in records]==list(range(1,n+1)),
            "Baseline must have contiguous one-based frame numbers")
    require(all(abs(r["timestamp_seconds"]-i/fps)<1e-5 for i,r in enumerate(records)),"Baseline timestamp mismatch")
    views={}; own=[]; shifts=[]; detected=0; last=None; w,h=size
    for i,r in enumerate(records):
        vp=box([r["crop_left"],0,r["crop_right"],h],size,"baseline viewport")
        require(vp[2]-vp[0]==int(h*9/16),"Unexpected baseline crop width")
        require(abs((vp[0]+vp[2])/2-r["crop_center_x"])<1e-8,"Baseline center mismatch")
        if last is not None:
            shift=abs((vp[0]+vp[2])/2-last); shifts.append(shift)
            require(abs(shift-r["crop_displacement_px"])<1e-8,"Baseline displacement mismatch")
        else: require(r["crop_displacement_px"] is None,"First displacement should be null")
        last=(vp[0]+vp[2])/2
        detected+=int(r["selected_detected"] is True)
        val=r["selected_bbox_visibility"]
        if val is not None:
            require(r["selected_detected"] is True and type(val) in (float,int) and isfinite(val) and 0<=val<=1,
                    "Invalid baseline subject score")
            own.append(val)
        views[i]=vp
    require(len(own)==summary["visibility_sample_count"] and
            abs(100*mean(own)-summary["mean_selected_bbox_visibility_pct"])<1e-8 and
            abs(100*detected/n-summary["selected_detection_rate_pct"])<1e-8 and
            abs(mean(shifts)-summary["mean_crop_displacement_px"])<1e-8,"Baseline summary not reproduced")
    return views

def compare(visibility_report,windows,n,baseline_summary,audit):
    rows=[]
    for row in visibility_report["rows"]:
        i=row["frame_id"]
        base=float(visibility(row["reference_bbox"],windows[i]))
        adaptive=row["adaptive_visibility"]
        rows.append(dict(frame_id=i,scene_id=row["scene_id"],reference_subject_id=row["reference_subject_id"],
                         reference_bbox=row["reference_bbox"],baseline_visibility=base,
                         adaptive_visibility=adaptive,difference_pp=100*(adaptive-base)))
    def stats(rr,total=None):
        a=[r["adaptive_visibility"] for r in rr]; b=[r["baseline_visibility"] for r in rr]
        return dict(matched_frames=len(rr),baseline=summarize(b,total),adaptive=summarize(a,total),
                    mean_difference_pp=mean(r["difference_pp"] for r in rr) if rr else None,
                    median_difference_pp=median(r["difference_pp"] for r in rr) if rr else None,
                    improvement_over_one_pp=sum(r["difference_pp"]>1 for r in rr),
                    decline_over_one_pp=sum(r["difference_pp"]<-1 for r in rr),
                    within_one_pp=sum(abs(r["difference_pp"])<=1 for r in rr),
                    adaptive_better=sum(x>y+1e-9 for x,y in zip(a,b)),
                    baseline_better=sum(y>x+1e-9 for x,y in zip(a,b)),
                    equal=sum(abs(x-y)<=1e-9 for x,y in zip(a,b)))
    scenes=[dict(scene_id=sid,**stats([r for r in rows if r["scene_id"]==sid]))
            for sid in sorted({r["scene_id"] for r in rows})]
    return dict(phase="121.3.1.3.6.4",scope="shared upstream reference bbox; both viewport geometries on same frames",
                not_ground_truth=True,subject_identity_equivalence_verified=False,
                matched=stats(rows,n),scenes=scenes,rows=rows,
                unmatched_original_baseline=dict(detection_rate_pct=baseline_summary["selected_detection_rate_pct"],
                    own_selected_subject_mean_visibility_pct=baseline_summary["mean_selected_bbox_visibility_pct"],
                    samples=baseline_summary["visibility_sample_count"]),
                timing_diagnostics=dict(baseline_full_pipeline_seconds=baseline_summary["end_to_end_seconds"],
                    adaptive_cached_diagnostic_seconds=audit["elapsed_seconds"],
                    adaptive_render_only_seconds=audit["render_seconds"],
                    timing_scopes_equivalent=False,speedup_claim_authorized=False))
