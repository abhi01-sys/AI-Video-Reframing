# 123 — Integrated single-subject diagnostics and optimization

## Subphases
- 123.1: source-bound cache and scene-level subject selection, optional external overrides.
- 123.2: policy-constrained x/y crop smoothing and conservative transition mitigation.
- 123.3: streaming full-video RGB rendering, source/audio/frame/timing verification, audit.

The default ranking is a transparent heuristic: 60% track coverage across scene frames, 25% mean normalized subject bbox area, 15% mean confidence. This improves track consistency but does not identify a speaker or understand natural-language requests. The existing full agent/Ollama/SAM/Grounding DINO pipeline is not replaced or silently executed. Use selected scene overrides for explicit priorities.

The viewport is the largest integer exact 9:16 crop (9k x 16k) within the source. For an eligible bbox we project EMA positions into integer intervals satisfying the requested area-overlap threshold. Consecutive crop runs must meet min-run. Without fallback permission, abstentions block the full render. If fallback is permitted, fit uses a full-source foreground and blurred covering background. Scene-hold replaces a scene's mixed layouts with all-fit whenever a crop interval is unresolved. It prevents mid-scene composition switches, but may increase fallback and reduce subject size; evaluate both variants. It does not implement animated crossfade/zoom.

Cache schema `reframe-tracks-v1` uses source_sha256, width, height, fps (canonical rational string), total_frames, detector provenance, and frames containing frame_id, scene_id, detections (integer track_id, integer XYXY bbox, float confidence). Each scene ID is consecutive and begins at 1. The file must be named its source SHA256 plus .json under the cache directory. The program validates source hash, frame count, dimensions and timing. External-cache data are only as trustworthy as their generation process; do not forge association fields.

## Bridge your earlier agent metadata

The included examples/legacy_test2_metadata.json is an exact copy of the previously submitted unified metadata. It contains complete scene person trajectories and primary object IDs. For test2, associate it explicitly with the previously reported source hash and output an optional subject-selection override. The importer remaps scene-local track IDs uniquely (used for source-bound scene selection, **not** comparable to the original global baseline track IDs).

```powershell
python -m final_reframing_122_124.phase_123.legacy_metadata_adapter `
  --source input/test2.mp4 `
  --metadata final_reframing_122_124/phase_123/examples/legacy_test2_metadata.json `
  --expected-source-sha256 fd7bf6952f6f953c6b2289775e15464d7336ca75659c6d467c0fce520960ad12 `
  --cache-dir output/benchmarks/legacy_agent_cache `
  --selection-output output/benchmarks/legacy_agent_selection.json

python -m final_reframing_122_124.phase_123.integrated_pipeline `
  --source input/test2.mp4 `
  --cache-dir output/benchmarks/legacy_agent_cache `
  --selection output/benchmarks/legacy_agent_selection.json `
  --directory output/benchmarks/phase123_legacy `
  --threshold 0.65 --alpha 0.1 --allow-partial --allow-fallback --layout scene_hold
```

No YOLO rerun is needed for this explicit legacy import. Original metadata lacked its own source hash; this verifies current source identity and consistency but cannot establish historical provenance. Keep this cache separate from the fresh-detector benchmark protocol. Legacy imported data are not an independent new experiment. The existing semantic/agent code remains intact.

## Optional subject override

Source-bound selection JSON schema:
```json
{"schema":"reframe-selection-v1","source_sha256":"REPLACE_WITH_ACTUAL_SOURCE_SHA256","scene_tracks":{"1":2}}
```
Scene keys are strings, values are actual track IDs that appear in that scene's cache. Read the generated plan/cache before using overrides. If absent, the transparent scene ranking is used. A missing selected track is not replaced with an unverified identity.

The program never overwrites a source or previous output. New output directories are required. Supported input video must have one fixed-rate, square-pixel, zero-start video stream; input audio must be MP4 stream-copy compatible. If any verification fails, report the error; do not weaken checks. Production authorization and human visual quality remain false even when diagnostic media checks pass.
