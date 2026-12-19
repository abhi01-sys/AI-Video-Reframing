# Benchmark protocol, results and evidence

Two experiments are reported separately: historical replay on three private clips using tracker-derived references, and an original synthetic demonstration of the Phase 130.2 geometry and renderer. Neither proves real-world identity accuracy.

## 1. Historical matched replay (Phase 122)

Protocol: **cached_detector_replay_v1**. The persistent-target baseline and adaptive candidates replay the same cached CPU YOLO + ByteTrack detections. Reference boxes are shared tracker proxies derived from scene-local target geometry, not independently labeled human ground truth. Three of three attempted clips completed: **851 source frames; 713 reference frames**.

- Reference coverage = area(reference bbox intersect viewport) / area(reference bbox). Full-source fit generally retains the complete box but may make the subject small.
- Common reference frames = reference frames with renderable geometry for both baseline and candidate. Paired coverage is a macro average over eligible clips, not a pooled frame-weighted estimate.
- Crop and renderable share = macro average over the three source timelines; renderable geometry does not necessarily mean every variant was exported.
- Crop-only coverage restricts the paired comparison to candidate crop frames.
- Motion = source-pixel viewport displacement on paired adjacent within-scene crop frames.
- Occupancy = recorded reference size relative to visible layout area.
- A difference in percentage points (pp) is not a relative percentage improvement.

| Configuration | Paired clips | Common frames | Baseline coverage | Candidate coverage | Difference | Actual crop share | Renderable share |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flexible mixed | 3 | 713 | 75.34% | 83.31% | +7.97 pp | 69.14% | 100.00% |
| Flexible no fallback | 3 | 534 | 78.68% | 78.90% | +0.22 pp | 69.14% | 69.14% |
| Flexible no smoothing | 3 | 713 | 75.34% | 83.96% | +8.63 pp | 69.14% | 100.00% |
| Flexible scene-hold | 3 | 713 | 75.34% | 100.00% | +24.66 pp | 0.00% | 100.00% |
| Balanced mixed | 1 | 99 | 94.15% | 93.43% | −0.72 pp | 9.09% | 9.09% |
| Strict mixed | 1 | 42 | 97.74% | 100.00% | +2.26 pp | 3.86% | 3.86% |

[Anonymized report extract](evidence/historical_benchmark_extract.json) · [Full-precision CSV](evidence/historical_benchmark.csv). The archived raw report digest matches the experiment manifest. The private clips, source paths, individual source fingerprints and person-level coordinates are intentionally not published.

### Interpretation

- Flexible mixed's +7.97 pp includes full-source fit. Restricting the comparison to matching true-crop frames gives 78.68% versus 78.90% (+0.22 pp).
- On equivalent flexible-mixed crop-motion pairs, macro mean motion fell from 4.38 to 2.06 source pixels/frame (about 52.9% lower). This is a geometric smoothness measure, not subjective quality.
- Flexible mixed candidate reference occupancy was 67.88%; scene-hold occupancy was only 12.52%. Scene-hold reached 100% coverage through **zero true crop frames**. This motivated the subsequent crop-first and reference-guided designs.
- Balanced and strict configurations had eligible paired coverage on only one clip. Their sample subsets differ from flexible configurations.
- Timing scopes were not equivalent; no end-to-end speedup is claimed.
- Phase 123 integration separately rendered one 363-frame source using flexible mixed: 204 actual crop frames and 159 fit-with-blur frames, with 363 frames verified at 30 FPS and 1080 × 1920 and source audio preserved. Visual quality was not certified.

### Reproducibility

The historical reports were supplied from earlier developer runs. Private input footage is excluded. If the earlier research package is retained locally, use its Phase 122 benchmark and Phase 123 integration documentation with authorized clips, the exact local weights/configuration and equivalent caches. The public aggregate alone cannot reproduce the private historical evaluation.

## 2. Current original synthetic demonstration (Phase 130.2)

[Comparison video](demo/comparison.mp4) · [Machine-readable report](demo/demo_report.json) · [Synthetic geometry](demo/synthetic_geometry.json).

- Source: original 1024 × 576 animation, 24 FPS, six seconds, 144 frames, two known shot IDs.
- Output: 360 × 640 portraits, same frame count and FPS, synthesized source audio.
- Fictional character A is the intended target and B is a deliberately larger, spatially separated distractor. A changes outfit after the cut.
- Both planners receive an identical simulated tracking cache. A is observed on 64 scene-1 frames; eight have missing detections. Scene 2 has no A detections and seven programmatically supplied manual box references. The generated target box provides known reference geometry on every frame.
- This designed failure case demonstrates explicit selection and actual rendered geometry, not general accuracy or automatic identity recognition.

| Metric | Baseline replay | Reference-guided |
|---|---:|---:|
| Actual crop frames | 144 | 144 |
| Verified output size | 360 × 640 | 360 × 640 |
| Mean known target A box coverage | 0.00% | 100.00% |
| Original audio preserved | Yes | Yes |

The 0% versus 100% result is expected from the deliberately separated characters. It must **not** be used as a real-world performance claim. No model inference occurs. Guided geometry evidence: 64 synthetic tracked frames, 7 manual references, 73 interpolated frames, zero edge holds, zero fit frames. Maximum missing run permitted: 12 frames at 24 FPS.

Recreate from the root using:

```bash
python scripts/generate_portfolio_demo.py --directory output/portfolio_demo
```

Use a new directory. The script generates the original source, validates the synthetic cache, calls the real planners and renderer, creates the comparison and writes verification evidence.

## 3. Regression suite (Phase 130.2)

[Validation report](evidence/phase130_2_validation.json): 40 Python tests passed, zero failures/errors/skips, both Node mock-DOM checks passed. The tests cover parser, configuration, geometry, encoding, local service, cleanup, explicit references and manual-scene recovery. The real-browser test could not complete in the build environment because a functioning Chromium binary was unavailable. Real model inference and tracking accuracy on the original user footage remain unverified.

## 4. Evaluation still required

Use independent frame-level annotations on appropriately licensed clips: frequent cuts, close-ups, similar-looking people, occlusion and clothing changes. Hold source/model/target and timing scope constant. Report actual crop share, target visibility, human-labeled selection errors, missing geometry, motion/acceleration, media verification and runtime separately; include failures as well as successes.
