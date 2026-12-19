# Final AI Video Reframing package — Phases 122, 123 and 124

One ZIP, three clearly separated phase folders. Extract `final_reframing_122_124/` under the AIVideoReframing project root. Do not replace any existing src/agent files. All commands below are run from that project root in the active (video-processing) environment.

## What and why (Hinglish)

- **122 — Benchmark + ablations:** Same detector observations se multiple videos par baseline, adaptive crop, threshold, smoothing aur fallback compare karenge. Isse cached evidence par controlled comparison milega.
- **123 — Integration:** Source-hash-bound tracking cache, scene-level subject priority, crop constraints, optional fit fallback, FFmpeg verified output ko ek runnable pipeline mein connect karenge. Scene-hold mode abrupt within-scene layout changes ko avoid karta hai, lekin kabhi poori scene mein fallback use karega.
- **124 — Documentation:** Actual reports ke numbers se research draft, tables, reproducibility manifest aur GitHub README generate karenge. Synthetic results ko paper mein real data ke roop mein use nahi karenge.

## Folder structure

```text
final_reframing_122_124/
  phase_122/
    benchmark.py
    metrics.py
    README.md
  phase_123/
    integrated_pipeline.py
    tracking_cache.py
    planning.py
    rendering.py
    legacy_metadata_adapter.py
    media.py
    README.md
    examples/legacy_test2_metadata.json
  phase_124/
    research_bundle.py
    evidence/previous_test2_quality_report.json
    interview_notes.md
    README.md
  test_final_package.py
  validation_results.txt
  README.md
```

## Prerequisites

Use local `yolo11n.pt` weights from the earlier baseline, Pillow, Ultralytics, OpenCV, FFmpeg and FFprobe. CPU is supported. Do not install a second OpenCV variant if your current environment works.

```powershell
python -c "import PIL, cv2, ultralytics; print(PIL.__version__, cv2.__version__, ultralytics.__version__)"
ffmpeg -version
ffprobe -version
Test-Path yolo11n.pt
```

If model weights are at a different local path, pass that path using `--model`. The script intentionally does not download a new model.

## Step 0 — Verify package

```powershell
python -m final_reframing_122_124.test_final_package
```

## Phase 122 — Multi-video benchmark (122.1–122.4)

Keep at least two distinct clips in input/. Use only videos you have permission to process; add varied scenes and ideally independent human reference boxes. The command below runs geometric ablations and renders three complete variants per clip. On a CPU this can take time; remove `--render` for a quicker geometry-only study.

```powershell
python -m final_reframing_122_124.phase_122.benchmark `
  --input-dir input `
  --model yolo11n.pt `
  --cache-dir output/benchmarks/final_tracking_cache `
  --directory output/benchmarks/phase122 `
  --render
```

Alternatively use `--videos input/test1.mp4 input/test2.mp4` in place of `--input-dir input`. Files with identical SHA256 are not counted twice. Each run needs a new output directory. Fixed-rate unsupported media, tracking errors, or render errors are explicitly reported; do not remove failed clips from the study or weaken timing checks to make all results pass.

Output:
- output/benchmarks/phase122/multi_video_report.json
- output/benchmarks/phase122/results.csv
- per-clip plans.json, clip_report.json and, if requested, rendered MP4s.
- source-hash-keyed tracking caches in output/benchmarks/final_tracking_cache.

The baseline is a controlled replay of your historical persistent-largest-person logic using the same cached detections; it is not the original complete OpenCV baseline or semantic pipeline run. Detector/scene configuration changes require a new cache directory. Default references are shared selected-track proxies, not independent annotations. See phase_122/README.md for the optional reference JSON schema and ablation protocol.

## Phase 123 — Final candidate integration (123.1–123.3)

The default scene-hold mode mitigates abrupt layout changes by choosing fit-with-blur throughout a scene if any crop interval is ineligible. This conservative tradeoff is evaluated in Phase 122. It is not continuous animated zoom interpolation.

```powershell
python -m final_reframing_122_124.phase_123.integrated_pipeline `
  --source input/test2.mp4 `
  --model yolo11n.pt `
  --cache-dir output/benchmarks/final_tracking_cache `
  --directory output/benchmarks/phase123 `
  --threshold 0.65 --alpha 0.1 --min-run 15 `
  --allow-partial --allow-fallback --layout scene_hold
```

Output: output/benchmarks/phase123/reframed.mp4, plan.json and integration_report.json. The diagnostic render verifies frame count, dimensions, CFR timing, source hash and original audio packet payload/timing. Scene-hold may yield zero portrait crops for some videos; this is recorded honestly, not labeled a crop success. Use `--layout mixed` if you intentionally prefer the previous mixed-layout behavior. Without explicit partial/fallback flags, unauthorized operations are blocked.

**Existing agent evidence bridge:** phase_123/README.md includes an optional adapter for your existing unified_scene_metadata.json and scene-primary selections. The default command above uses fresh or cached YOLO evidence, **not** the full earlier multimodal/LLM agent. The previous production path remains unchanged. The bridge records legacy metadata association but cannot prove original historical source provenance.

## Phase 124 — Research draft and documentation (124.1–124.3)

After the other two reports exist:

```powershell
python -m final_reframing_122_124.phase_124.research_bundle `
  --benchmark output/benchmarks/phase122/multi_video_report.json `
  --integration output/benchmarks/phase123/integration_report.json `
  --directory output/research/final_package
```

Output:
- research_draft.md
- github_readme.md
- results_table.csv
- experiment_manifest.json

Paper narrative uses the supplied historical test2 report separately from the new controlled replay. It discloses unsuccessful clips, proxy references, sample denominators and timing limitations. Related-work citations and independent labels remain author tasks. The generated text is a working draft, not a claimed final, peer-reviewed paper.

## Send for final review

Upload multi_video_report.json and integration_report.json. If possible, share a screenshot or short output sample for the scene-hold candidate. Upload research_draft.md if you want me to review the study conclusions and help finalize the paper.

## Validation completed here

12/12 tests passed: constraints, permissions, scene hold, baseline matching, ablation, source/hash checks, legacy metadata conversion, synthetic two-clip benchmark, real FFmpeg render/audio packet verification, research-report guard. Actual YOLO inference and real multi-video evaluation were **not** possible here because your source MP4s and local trained weights are unavailable in this workspace. No real multi-video statistics were fabricated.
