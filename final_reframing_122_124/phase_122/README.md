# 122 — Multi-video benchmarking and ablation

## Subphases
- 122.1: source discovery, unique SHA256, source-bound tracking cache.
- 122.2: same detection evidence, fixed common reference boxes, baseline and adaptive replay.
- 122.3: threshold/fallback, smoothing and scene-hold ablations.
- 122.4: per-video reports, reproducible descriptive macro averages, CSV and optional verified renders.

## Presets

| Variant | Threshold | Alpha | Fallback | Layout policy |
|---|---:|---:|---|---|
| baseline | n/a | 0.25 | no | persistent single crop |
| flex_mixed | .65 | .1 | yes | mixed |
| flex_no_smoothing | .65 | 1.0 | yes | mixed |
| flex_no_fallback | .65 | .1 | no | mixed |
| balanced_mixed | .85 | .1 | no | mixed |
| strict_mixed | 1.0 | .1 | no | mixed |
| flex_scene_hold | .65 | .1 | yes | scene_hold |

Use flex_no_fallback vs balanced_mixed vs strict_mixed for the threshold-only comparison: fallback disabled for each. Use flex_mixed vs flex_no_fallback to isolate fallback authorization. Use flex_no_smoothing vs flex_mixed to isolate alpha, and flex_mixed vs flex_scene_hold for the composition policy comparison. They are evaluated on the same detections. Because methods abstain on different frames, per-variant comparisons report sample counts and shared crop-only coverage as well as all-renderable geometry.

Full-source fit covers a known in-frame reference box geometrically but may make it tiny. Subject occupancy is included to avoid interpreting fallback coverage alone as a victory. Missing boxes remain unknown. Abstentions are not assigned artificial visibility scores. Motion is measured only on common adjacent crop pairs in the same scene; boundaries are excluded. Report macro per-video means with sample counts (not significance tests).

## Optional independent reference annotations

If you annotate videos independently, create a directory (for example `references/`) with one JSON per source named its actual 64-character lowercase SHA256 plus `.json`. On PowerShell:
```powershell
(Get-FileHash input/test2.mp4 -Algorithm SHA256).Hash.ToLower()
```
Example SCHEMA ONLY; replace the placeholders with actual source hashes and independently checked source-resolution integer XYXY boxes. Frame IDs are zero-based. Omit uncertain/missing frames, or mark bbox null. Do not invent boxes.

```json
{
  "schema": "reframe-reference-v1",
  "source_sha256": "REPLACE_WITH_ACTUAL_SOURCE_SHA256",
  "frames": [
    {"frame_id": 0, "bbox": null}
  ]
}
```
Add `--reference-dir references` to the benchmark command. Files with no reference JSON use the shared tracker proxy. Reference-supplied results remain separately labeled as user-provided, unreviewed annotations; they are not automatically ground-truth verified. If no reference geometry exists, metrics are null and the multi-clip study requires at least two evaluable clips. Results are not pooled between detector families or reference cohorts.

Use diverse clips of conversation, movement, wide shots, foreground occlusion, rapid scene cuts and multiple people. Record source permissions/selection criteria separately; never publish private footage. The benchmark validates exact duplicate files by hash, not semantic near-duplicates.
