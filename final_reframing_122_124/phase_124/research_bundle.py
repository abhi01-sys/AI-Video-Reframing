"""Phase 124: generate an evidence-grounded draft, reproducibility manifest and project README."""
import argparse
import csv
import json
from pathlib import Path
from ..phase_123.tracking_cache import load,save_new
from ..phase_123.media import sha256
from ..phase_123.policy_geometry_validator import require
from ..phase_122.metrics import aggregate

ROOT=Path(__file__).resolve().parent

def fmt(v,d=2):return "N/A" if v is None else f"{v:.{d}f}"
def clean(v):return str(v).replace("|","/").replace("\n"," ")
def prior_summary(p):
    require(p["phase"]=="121.3.1.3.6" and p["geometry_evaluation_passed"] and p["local_media_evaluation_passed"],
            "Historical evaluation is not completed")
    m=p["baseline_comparison"]["matched"];c=p["camera_motion"]["metrics"]
    return dict(frames=p["frame_count"],matched=m["matched_frames"],baseline=m["baseline"]["mean_pct"],
                adaptive=m["adaptive"]["mean_pct"],difference=m["mean_difference_pp"],
                median_difference=m["median_difference_pp"],
                wins=m["adaptive_better"],losses=m["baseline_better"],ties=m["equal"],
                motion_baseline=c["baseline"]["displacement_px_per_frame"]["mean"],
                motion_adaptive=c["adaptive_smoothed"]["displacement_px_per_frame"]["mean"],
                source_hash=p["provenance"]["actual_source_sha256"])

def generate(benchmark_path,integration_path,outdir):
    benchmark_path,integration_path,outdir=map(Path,(benchmark_path,integration_path,outdir))
    require(not outdir.exists(),"Choose a new documentation output directory")
    b=load(benchmark_path);i=load(integration_path);prior_path=ROOT/"evidence"/"previous_test2_quality_report.json"
    prior=prior_summary(load(prior_path))
    require(b["phase"]=="122" and b["protocol"]=="cached_detector_replay_v1" and i["phase"]=="123",
            "Unexpected report schema")
    completed=[x for x in b["videos"] if x["status"]=="completed"]
    require(len(completed)==b["completed_clips"] and len(b["videos"])==b["attempted_clips"] and
            len({x["source_sha256"] for x in completed})==len(completed),"Inconsistent source accounting")
    require(all(x["detector"]["name"]!="synthetic_fixture" for x in completed),
            "Synthetic smoke-test results cannot be used in a research draft")
    require(b["aggregate"]==aggregate(b["videos"]),"Aggregate metrics do not reproduce")
    results=b["aggregate"]
    evidence_status="Multi-video geometry results available" if b["multi_video_geometry_evaluation_passed"] else "Incomplete multi-video evaluation"
    integration_status=i["stage"]
    if integration_status=="diagnostic_completed":
        require(i["render"]["diagnostic_execution_passed"] is True and
                i["render"]["media_verification"]["output_video_verified"] is True,
                "Integration report lacks media verification")
    head="| Reference cohort | Detector | Variant | Clips | Paired frames | Baseline coverage % | Candidate coverage % | Mean change pp | Crop fraction % | Renderable fraction % | Ref. occupancy % |\n|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines=[head]
    for r in results:
        lines.append("| "+" | ".join([clean(r["reference_type"]),clean(r["detector"]),r["variant"],str(r["videos"]),
             str(r["common_reference_frames"]),fmt(r["baseline_visibility_pct"]["macro_mean"]),
             fmt(r["candidate_visibility_pct"]["macro_mean"]),fmt(r["mean_difference_pp"]["macro_mean"]),
             fmt(100*r["crop_fraction_macro"]),fmt(100*r["renderable_fraction_macro"]),
             fmt(r["candidate_matched_reference_occupancy_pct"]["macro_mean"])])+" |")
    table="\n".join(lines) if results else "No completed aggregate results."
    failures="\n".join(f"- {clean(r['filename'])}: {clean(r.get('error','not completed'))}" for r in b["videos"] if r["status"]!="completed") or "- No clip-processing failures reported."
    paper=f"""# Evaluating Visibility-Constrained Adaptive Portrait Video Reframing

**Working research draft — results from local reports, not peer reviewed.**

## Abstract
We evaluate adaptive 9:16 video reframing using visibility-constrained subject crops, scene-aware track selection, temporal smoothing and explicitly permitted full-source fallback. The earlier test2.mp4 diagnostic used {prior['matched']} common tracker-reference boxes: mean coverage was {prior['baseline']:.2f}% for the baseline and {prior['adaptive']:.2f}% for adaptive cropping, with mean within-scene displacement of {prior['motion_baseline']:.2f} and {prior['motion_adaptive']:.2f} source pixels per frame, respectively. The controlled extension attempted {b['attempted_clips']} clips and completed {b['completed_clips']}. {evidence_status}. Tracker-derived references and manually provided, unaudited annotations are reported separately. The experiments do not establish semantic identity accuracy or subjective viewing quality.

## Introduction
A fixed portrait crop can omit a subject when content changes or subjects span a landscape frame. Our diagnostic architecture separates crop geometry, coverage thresholds, fallback policy, and camera smoothing. We study coverage and within-scene motion while preserving source timeline and audio.

## Methods
- Historical pipeline: existing tracking, scene-level reasoning and independent adaptive diagnostic renderer. Its original source-binding limitations are retained.
- Controlled extension: one source-bound YOLO/ByteTrack cache per clip, or an explicitly identified imported metadata cache. A lightweight frame-difference scene detector is used on newly tracked clips.
- Baseline replay: persistent selected track, largest-person initialization, one-second missing-track timeout and EMA alpha 0.25. This is a controlled reconstruction, not a bit-identical rerun of the original OpenCV baseline.
- Adaptive: scene-level ranking from duration, average area and confidence, exact 9:16 maximum viewport; constrained x/y placement, EMA, contiguous minimum run of 15 frames, optional full-source fit-with-blur. A scene-hold ablation removes intra-scene layout changes by holding fit when a scene contains any unresolved crop interval.
- Ablations: flexible (65%), balanced (85%), strict (100%); compare same threshold with and without fallback; compare alpha 0.1 and 1.0 on the same policy; compare mixed-layout and scene-hold. No fallback or partial crop is silently authorized.
- Geometry: reference coverage is bbox intersection / bbox area. Full-source fit covers the in-frame reference box but may shrink it in the output. Report occupancy and crop/fit/abstain separately; abstentions are not imputed as 0% or 100%. Comparisons share the same frame IDs and reference boxes for each method pair.
- Camera: compare common consecutive crop-crop pairs within scenes, excluding cuts and layout changes. Horizontal displacement uses source pixels per frame.
- Media: render selected complete variants only if requested, verify source hash, decoded frame count, CFR timing, output dimensions, and source audio packet payload/timing. No production authorization follows from these checks.

## Earlier single-video diagnostic (reported separately)
- Source frames: {prior['frames']}; matched crop frames: {prior['matched']}.
- Mean change: {prior['difference']:.2f} percentage points; median paired change: {prior['median_difference']:.2f} pp.
- Adaptive better on {prior['wins']} frames, baseline better on {prior['losses']}, ties {prior['ties']}.
- Scene 5 accounted for the largest improvement (different reference subject selection). Excluding it, adaptive average matched coverage was approximately 0.89 pp lower. Avoid a universal superiority claim.
- One layout switch at 1.10 seconds showed a large planned scale change. The new scene-hold option is conservative rather than a smooth zoom interpolation.
- Cached adaptive timing and original full baseline timing are not equivalent. No end-to-end speedup claim is made.

## Controlled multi-video results
{table}

Values are descriptive macro averages across the videos with available paired samples in each reference/detector cohort. Different variant rows may compare different frame subsets because abstentions are excluded from the shared renderable-reference set; consult per-video denominators and crop-only comparisons. Full-source fallback may inflate geometric coverage at the expense of subject prominence. This is not a ground-truth or preference metric.

Render requested: {b['render_requested']}. All requested render diagnostics verified: {b['all_requested_renders_verified']}. Integration stage: {integration_status}. A local diagnostic pass is not production authorization.

### Failed or excluded clips
{failures}

## Limitations and threats to validity
- A shared tracker proxy is not independent ground truth and is aligned with adaptive subject ranking. Human annotations should be prepared independently before running the comparison.
- Subject prioritization is based on simple tracking evidence; it is not active-speaker recognition or an LLM semantic instruction parser. Agentic metadata can be imported, but this controlled extension does not execute the original full semantic stack.
- The scene detector is a heuristic; missed/false scene cuts are possible.
- Source-bound cache hashes establish current file linkage; imported legacy metadata does not retroactively establish original generation-time source provenance.
- Scene-hold avoids mid-scene layout cuts but can reduce subject prominence by using fallback for an entire scene. Smooth transition interpolation still requires a separate design and validation.
- Only supported constant-frame-rate (CFR), square-pixel, zero-start sources and stream-copy-compatible MP4 audio are handled; failed clips remain visible.
- No inferential statistics or generalization guarantee. A proper study needs enough independent clips, documented licensing, independent annotations, reproducible splits, and human perceptual review.

## Related work and references
[Author task: add independently verified primary literature for object detection, ByteTrack, video reframing, shot detection, and temporal stabilization. Cite exact model/software versions and their official publications. No fabricated bibliographic entries are included.]

## Conclusion
The supplied experiments support a bounded study of visibility-constrained crop geometry and camera motion. The historical single-video result and the new controlled replay experiment must remain separate. Conclusions about semantic understanding, visual preference, efficiency, or generalization require additional evidence.

## Reproducibility
See experiment_manifest.json, results_table.csv, and the phase 122/123 run instructions. The user's input clips and model weights are not redistributed in this package.
"""
    github=f"""# AI Video Reframing
A research prototype for converting landscape video to portrait 9:16 while preserving the selected subject and original audio.

## Features
- YOLO person tracking with ByteTrack (CPU-capable)
- Source-hashed detection cache, scene-aware track ranking and optional scene overrides
- Visibility-constrained crop trajectory and EMA smoothing
- Explicit fit-with-blur fallback and scene-hold transition policy
- FFmpeg frame/audio verification and multi-video ablation reports

## Current status
Experimental diagnostic implementation; integration report stage: {integration_status}. Production authorization and independent visual-quality certification are not asserted.

## Run
Extract the final_reframing_122_124 folder under the project root. Use the documented module commands in its top-level README, existing local YOLO weights, Pillow, OpenCV, Ultralytics, FFmpeg and FFprobe.

## Evidence
- Historical test2: {prior['difference']:.2f} pp mean matched bbox coverage change; single-video only.
- Controlled replay: {b['completed_clips']}/{b['attempted_clips']} clips completed.
- Details: research_draft.md and results_table.csv. Do not present tracker proxy geometry as human ground truth.

## License and privacy
Use videos you own or have permission to analyze. Do not commit private source clips, output videos, weights, or per-person tracking data. Confirm code and dataset licenses before publishing.
"""
    outdir.mkdir(parents=True,exist_ok=False)
    (outdir/"research_draft.md").write_text(paper,encoding="utf-8")
    (outdir/"github_readme.md").write_text(github,encoding="utf-8")
    with (outdir/"results_table.csv").open("x",newline="",encoding="utf-8") as f:
        columns=["reference_type","detector","variant","videos","common_reference_frames","baseline_mean_pct","candidate_mean_pct",
                 "mean_difference_pp","crop_fraction","renderable_fraction","candidate_occupancy_pct"]
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader()
        for r in results:writer.writerow(dict(reference_type=r["reference_type"],detector=r["detector"],variant=r["variant"],
            videos=r["videos"],common_reference_frames=r["common_reference_frames"],baseline_mean_pct=r["baseline_visibility_pct"]["macro_mean"],
            candidate_mean_pct=r["candidate_visibility_pct"]["macro_mean"],mean_difference_pp=r["mean_difference_pp"]["macro_mean"],
            crop_fraction=r["crop_fraction_macro"],renderable_fraction=r["renderable_fraction_macro"],
            candidate_occupancy_pct=r["candidate_matched_reference_occupancy_pct"]["macro_mean"]))
    save_new(outdir/"experiment_manifest.json",dict(phase="124",benchmark_report_sha256=sha256(benchmark_path),
         integration_report_sha256=sha256(integration_path),historical_report_sha256=sha256(prior_path),
         attempted_clips=b["attempted_clips"],completed_clips=b["completed_clips"],
         source_hashes=[r["source_sha256"] for r in completed],
         benchmark_geometry_passed=b["multi_video_geometry_evaluation_passed"],all_requested_renders_verified=b["all_requested_renders_verified"],
         integration_stage=integration_status,production_execution_authorized=False,
         independent_annotation_verified=False,visual_quality_verified=False,
         ready_for_publication=False,related_work_and_citations_required=True))
    return outdir

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark",required=True,type=Path);p.add_argument("--integration",required=True,type=Path)
    p.add_argument("--directory",required=True,type=Path);a=p.parse_args()
    print(generate(a.benchmark,a.integration,a.directory))
if __name__=="__main__":main()
