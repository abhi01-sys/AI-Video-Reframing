# Phase 121.3.1.3.6 — Adaptive Rendering Quality Evaluation

Six subphases bundled as one standalone evaluation package. Extract the folder into the **AIVideoReframing** project root. No previous code is overwritten and no model inference is repeated.

## What and why (Hinglish)

Ab sirf video generate hona sufficient nahi hai. Humein objectively compare karna hai: same subject box kitna retain hua, crop camera kitni move hui, scene boundaries aur layout switches kahan hain, aur original video/audio files sahi hain ya nahi. Is evaluation mein geometric metrics aur visual quality ko separate rakha gaya hai.

| Phase | Module |
|---|---|
| 121.3.1.3.6.1 | subject_visibility_evaluation.py |
| 121.3.1.3.6.2 | camera_motion_evaluation.py |
| 121.3.1.3.6.3 | layout_transition_evaluation.py |
| 121.3.1.3.6.4 | baseline_adaptive_comparison.py |
| 121.3.1.3.6.5 | source_provenance_verification.py |
| 121.3.1.3.6.6 | consolidated_quality_report.py |

The inputs directory contains your exact previous report snapshots, including baseline frame metrics, baseline summary, feasibility report, the three adaptive geometry reports, and your successful adaptive diagnostic audit. The snapshot manifest/checksums are generated for this evaluation; they are not signatures or historical generation-time source bindings. Four supporting modules from the previous package are included unchanged. The metadata_preview directory contains the actual computed geometry report and matched-frame CSV from those snapshots, **not** verification of actual media files.

## Windows PowerShell — one implementation round

Use your existing video-processing virtual environment, from the AIVideoReframing project root. Pillow, FFmpeg and FFprobe are required (already used in the previous phase). If Pillow is missing: `python -m pip install Pillow`.

### 1. Tests

```powershell
$pkg = "adaptive_quality_121_3_1_3_6"
python "$pkg/test_quality_evaluation.py"
```

### 2. Full evaluation

```powershell
python "$pkg/consolidated_quality_report.py" `
  --source input/test2.mp4 `
  --baseline output/benchmarks/baseline_instrumented/baseline_final.mp4 `
  --adaptive output/benchmarks/adaptive_rendering/adaptive_diagnostic.mp4 `
  --directory output/benchmarks/adaptive_quality
```

The three media inputs must be original files from the successful runs, not newly re-encoded copies. The evaluation checks the source and adaptive file SHA256 against the reports, verifies all three media timelines and verifies source/adaptive audio packet payloads and timings again. The original baseline summary did not contain a baseline video hash: the baseline file can only be checked for dimensions/timing and recorded with its current hash. If a hash fails, do not change an expected hash just to bypass the safety check.

The output directory must be new. Choose a different name if re-running. This evaluation does not modify media inputs.

Output files:
- quality_report.json — all six subphases consolidated; upload this.
- matched_frame_metrics.csv — 330 paired observations.
- visual_review.jpg — actual source, baseline and adaptive frame samples, including the layout switch at 1.1 s; inspect and upload if possible.

The contact sheet outlines the reference box (green), baseline crop (orange) and adaptive viewport (blue). The report additionally includes RGB MAE/PSNR for selected actual adaptive decoded frames versus the reconstructed expected Pillow renderer. These values measure render fidelity after lossy encoding, not aesthetic quality. A person needs to inspect the layout switch and subject appearance.

### Optional metadata-only execution

```powershell
python "$pkg/consolidated_quality_report.py" --metadata-only --directory output/benchmarks/adaptive_quality_metadata
```

No video files are opened in this mode. It produces a report and CSV only, not actual media verification.

## Findings already computed from your supplied reports

| Metric | Baseline | Adaptive |
|---|---:|---:|
| Shared reference box mean coverage (330 matched crop frames) | 71.11% | 81.53% |
| Minimum coverage | 0.00% | 65.01% |
| Frames at or above 65% coverage | 85.45% | 100.00% |
| Mean horizontal crop displacement (323 matched within-scene pairs) | 9.44 px/frame | 5.12 px/frame |
| Mean absolute acceleration (316 matched within-scene triples) | 2848.10 px/s² | 868.67 px/s² |

Mean geometric coverage improved by 10.42 percentage points, and matched mean displacement decreased by 45.73%. These are single-video descriptive statistics, not generalizable estimates. The paired median coverage difference is -0.21 percentage points. The adaptive method wins on 69, loses on 249, and ties on 12 frames using a 1e-9 fraction tie tolerance; 60 improve by more than 1 percentage point, 103 decline by more than 1 point, and 167 are within one point. The high mean benefit should NOT be represented as winning on most frames. Baseline viewport width is 641 pixels and adaptive width is 639 pixels (with exact 9:16 crop height), so small differences are expected.

The adaptive fallback covers 33 frames: 12 missing geometry and 21 below the permitted crop threshold. Full source foreground is retained in the planned fit layout, but their subject visibility is not numerically scored because the matched coordinates are unavailable. Do not average these frames as 0% or 100% subject coverage.

There is one intra-scene layout switch, at source frame 33 (1.10 s), with approximate source viewport-center change of 348.51 px and a 3.00x planned foreground scale change. This is a composition discontinuity, not ordinary same-layout camera jitter. It is flagged for human review, not a quality pass. Six source scene cuts are excluded from within-scene camera motion evaluation.

Timing scopes are different: the baseline includes tracking/model inference, while the adaptive diagnostic reused cached reports. No full-pipeline speedup claim is authorized.

## Revision and interview notes

- **Bounding-box coverage:** intersection area / reference box area. This is geometric, not segmentation accuracy or ground-truth subject recall.
- **Matched comparison:** each algorithm's viewport is evaluated against the same reference box at the same frame index. The baseline may have tracked a different subject; we evaluate how well each viewport covers the reference, not identity matching.
- **Motion stability:** absolute first difference of source-space crop center (px/frame) and absolute second difference (px/frame², converted to px/s²). Compare only common adjacent pairs/triples in the same scene and crop layout. This controls for cuts/fallback discontinuities and differing sample counts.
- **Layout transition:** change of composition mode. Viewport center and foreground scale changes are distinct from camera jitter; aesthetic problems require visual inspection.
- **Provenance:** establish current exact source/output hashes, verify report links and record all snapshot hashes. We cannot recover missing cryptographic binding of the original geometry to the source retroactively.
- **Why evaluate identical boxes?** Comparing baseline's own tracked person with adaptive's different chosen person confounds crop quality and subject selection.
- **Why do some adaptive frames lose despite a higher mean?** Reduction of large failures can improve the mean even when many small differences favor baseline.
- **Why not claim a paper-ready result?** One video, no independent ground truth, unbound original geometry, incomplete fallback reference boxes, and subjective quality still unverified. Later multi-video benchmarking and independent annotation are needed.
- **Complexity:** report evaluation O(N log N) due to quantile sorting; media verification and sample decoding stream through video frames. The contact sheet holds a bounded sample of frames in memory for this clip.
- **What was verified here?** 12 tests passed, including synthetic FFmpeg sample decoding, render review sheet, media hash linkage and audio packet verification. Metadata preview computed using your actual reports. Your actual MP4 media were not available here; run the complete local command before phase completion.

Production execution remains unauthorized. No source metadata was altered, no retroactive provenance claims, and no visual improvement claim without inspection.
