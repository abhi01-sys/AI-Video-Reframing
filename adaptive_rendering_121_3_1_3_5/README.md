# Phase 121.3.1.3.5 — Adaptive rendering diagnostics

All six subphases in one independent package. Extract this folder into the AIVideoReframing project root. Existing src/agent files are not modified or imported.

## What and why (Hinglish)

- Renderer: ab validated crop ko actual portrait frame mein convert karenge.
- Validator: har frame ka subject bbox aur crop viewport check karke actual visibility calculate karenge. Sirf reported percentage par trust nahi karenge.
- Mixed layout: crop aur fallback ko same timeline mein join karenge. Abstention ko silently crop mein convert nahi karenge.
- Unit tests: invalid geometry, missing bbox, unauthorized fallback aur normal frame rendering check karenge.
- Full-video diagnostic: sequentially original frames read karke 1080x1920 MP4 banayenge.
- Output/audio verification: frame count, FPS, duration, dimensions aur original audio stream ke packet hashes aur timestamps check karenge.

## Files

| Phase | File |
|---|---|
| 121.3.1.3.5.1 | adaptive_frame_renderer.py |
| 121.3.1.3.5.2 | policy_geometry_validator.py |
| 121.3.1.3.5.3 | mixed_layout_trajectory.py |
| 121.3.1.3.5.4 | test_adaptive_rendering.py |
| 121.3.1.3.5.5 | full_video_diagnostic.py |
| 121.3.1.3.5.6 | output_audio_verifier.py |

The inputs/ directory contains exact copies of your three submitted successful reports (canonical local filenames). No need to find or copy the previous reports manually. They are used read-only.

## Requirements and commands (Windows PowerShell)

Run from AIVideoReframing, with the existing video-processing environment active.
Pillow, FFmpeg and FFprobe must be available. This package uses Pillow for RGB image operations and FFmpeg for streaming decode/encode/mux. No model inference, GPU or tracker is required.

```powershell
python -c "import PIL; print(PIL.__version__)"
ffmpeg -version
ffprobe -version
```

If Pillow is missing: `python -m pip install Pillow`.

### 1. Run all unit, upstream geometry and synthetic media tests

```powershell
$pkg = "adaptive_rendering_121_3_1_3_5"
$inputs = "$pkg/inputs"
python "$pkg/test_adaptive_rendering.py" --integration "$inputs/visibility_policy_integration.json" --viewport "$inputs/visibility_viewport.json" --trajectory "$inputs/visibility_trajectory.json" --media-smoke
```

### 2. Build the flexible mixed timeline (optional standalone inspection)

```powershell
python "$pkg/mixed_layout_trajectory.py" --integration "$inputs/visibility_policy_integration.json" --viewport "$inputs/visibility_viewport.json" --trajectory "$inputs/visibility_trajectory.json" --policy flexible --allow-partial --allow-fallback --alpha 0.1 --output output/benchmarks/adaptive_rendering/mixed_layout_trajectory.json
```

Expected: 363 total frames, 330 crop candidates, 33 full-source blur fallback candidates, no abstentions.

### 3. Execute the complete diagnostic and audio verification

The expected source SHA256 below is taken from your earlier baseline instrumented run for input/test2.mp4. Do not substitute a hash merely to bypass a mismatch. Check that the source is the same video used to create the geometry.

```powershell
python "$pkg/full_video_diagnostic.py" `
  --source input/test2.mp4 `
  --expected-sha256 fd7bf6952f6f953c6b2289775e15464d7336ca75659c6d467c0fce520960ad12 `
  --integration "$inputs/visibility_policy_integration.json" `
  --viewport "$inputs/visibility_viewport.json" `
  --trajectory "$inputs/visibility_trajectory.json" `
  --policy flexible --allow-partial --allow-fallback --alpha 0.1 `
  --output output/benchmarks/adaptive_rendering/adaptive_diagnostic.mp4 `
  --audit output/benchmarks/adaptive_rendering/adaptive_diagnostic.json
```

The program rebuilds the plan from upstream reports rather than trusting an editable previously exported plan. It will write a diagnostic JSON even on most execution failures. New destination filenames are required for each run; do not overwrite the source. The final video is published only after verification passes. Send the newly generated adaptive_diagnostic.json for review. Inspect the output visually too.

Expected on the actual clip (not yet verified): 363 frames, 1080x1920, 30 FPS, 12.10 seconds, AAC audio preserved, zero dropped frames. Only the received audit can establish the result. If the source hash, CFR timing or packet-copy checks fail, do not weaken validation: share the error.

## Policy results from supplied geometry (all 18 alpha configurations validated)

| Policy | Minimum bbox visibility | Crop | Fallback | Abstain | Full timeline |
|---|---:|---:|---:|---:|---|
| Strict | 100% | 76 | 0 | 287 | Blocked |
| Balanced | 85% | 149 | 0 | 214 | Blocked |
| Flexible | 65% | 330 | 33 | 0 | Diagnostic eligible |

Strict is the default. Balanced needs --allow-partial. Flexible additionally needs --allow-fallback. Flexible changes the original no-background-effect instruction for fallback frames only and therefore must be a deliberate diagnostic choice. Fallback preserves the full source inside portrait output with a blurred background; it does not claim a subject was tracked. The entire source's original audio is copied, not shifted, shortened or re-encoded. No production execution is authorized.

## Revision and interview notes

**Bounding-box visibility:** Area of intersection divided by the original selected subject's bounding-box area. This is a geometric coverage metric, not a segmentation mask or semantic subject recognition.

**Policy-aware validation:** Validation that enforces explicit thresholds and permitted operations in addition to normal geometric constraints. Exact (integer-area) fractions are compared against the threshold; stored visibility is cross-checked.

**Mixed-layout timeline:** A frame-indexed sequence of heterogeneous layout jobs, retaining every source frame and scene boundary. Camera smoothing stays on the supplied trajectory; fallback uses a static full-source view.

**Audio preservation:** Stream-copy retains encoded audio packets without transcoding. We verify each packet's SHA256 hash, timing, count and codec properties, and check that final audio decodes. No-source-audio is explicitly reported, not called preserved.

**Why not just lower the original strict validator?** The strict production path retains its guarantee. Partial and fallback behavior stays isolated and explicitly authorized.
**What if a person's bbox is missing?** Strict/balanced abstain; flexible may compose the full scene without claiming subject visibility.
**Why check audio packets?** Duration alone cannot detect changed audio payloads, packet loss or timing offsets.
**Complexity:** Joining and validating N frames is O(N) time and O(N) for the stored timeline; rendering streams one RGB frame at a time, with pixel work proportional to source and output image sizes. Model inference is not repeated.
**Limitations:** Bbox coverage is not actual visible-body coverage; fallback/crop transitions may be abrupt. The renderer uses Pillow resampling rather than the existing OpenCV resize, so it is not bit-identical to that renderer. Source and output must have supported fixed-rate, zero-start video timing and square pixels. Audio must be stream-copy compatible with MP4; verification blocks rather than re-encoding incompatible audio. Source hash matches the earlier benchmark, but upstream geometry files lack embedded source hash, so their provenance is not independently established. Diagnostic flags remain distinct from production authorization. Actual test2.mp4 was not available in this workspace.

## Local validation completed here

- 14 frame-rendering and geometry tests passed.
- 18 report configurations passed (strict/balanced/flexible x six alphas); tampered stored visibility rejected.
- Actual FFmpeg smoke test: generated 18-frame clip (15 crops, 3 fit-with-blur), produced 1080x1920 H.264 output at 30 FPS, AAC packet hashes and timing preserved, source hash unchanged, 0 dropped frames. Incorrect source hash and blocked timeline were rejected.
- Actual user video must still run locally; the synthetic clip was temporary and is not bundled.
