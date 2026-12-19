# Phase 130.1 — Crop-first subject tracking and appearance targets

**What and why (Hinglish):** Pehle missing detection ya tight crop ki wajah se poora video blur-background fit ban sakta tha. Ab crop-first mode asli crop banata hai, subject ki location follow karta hai aur short detection gaps ko estimate karta hai. Agar target ka evidence nahi hai, app galat person ya blur layout silently choose nahi karta; processing rok kar reason batata hai.

This is a cumulative replacement of the Phase 130 local web app, not a replacement for the rest of the research project. Nothing is deployed publicly.

## Installation (Windows PowerShell)

1. Stop the running Uvicorn process with Ctrl+C. Download any previous job output first (job storage is temporary).
2. Back up/rename the old `reframing_web_app` directory. Extract the ZIP into the existing `AIVideoReframing` project root, which must now contain the new `reframing_web_app` directory.
3. Activate the existing `video-processing` environment. Existing Phase 130 dependencies and local YOLO weights are reused. If needed:

```powershell
uv pip install -r reframing_web_app/requirements-app.txt
$env:REFRAMING_MODEL_PATH = (Resolve-Path "yolo11n.pt").Path
```

4. For custom appearance matching, install the optional semantic dependency only if absent, and configure an **existing local CLIP model directory** containing the Transformers-compatible model, tokenizer and processor files. Replace the sample path below with the actual directory on your laptop. No model weights are bundled or downloaded automatically.

```powershell
uv pip install -r reframing_web_app/requirements-semantic.txt
$env:REFRAMING_CLIP_PATH = (Resolve-Path "C:\path\to\your\local\clip-model").Path
```

5. Start the server:

```powershell
python -m uvicorn reframing_web_app.app:app --host 127.0.0.1 --port 8000 --workers 1
```

Open http://127.0.0.1:8000 and hard-refresh (Ctrl+F5). Use Text instruction mode, upload your MP4, interpret the prompt, confirm Crop-first tracking and no background fallback, then Generate.

## Exact prompts

For the man in the provided screenshot (requires local CLIP):

```text
Track the person described as "a man wearing a dark brown overcoat, beige suit, gold-framed sunglasses and patterned tie" in 9:16 with crop-first tracking and responsive camera movement and flexible coverage and crop only.
```

For an ordinary main-person test without CLIP:

```text
Track the main person in 9:16 with crop-first tracking and responsive camera movement and flexible coverage and crop only.
```

The second prompt does **not** guarantee the same person across scene cuts. Do not use it when specific appearance selection is essential.

Manual settings: Single-subject crop; no effect; target Custom appearance (enter description without outer quotes); 9:16; flexible 65%; alpha 0.35; layout Crop-first tracking; minimum crop interval 1; fallback unchecked. All prior size presets remain available.

## Technical behavior and limits

- Old adaptive mixed/scene-hold modes still exist; blur fallback is opt-in. Scene-hold may blur a whole scene. Crop-first rejects fallback and foreground effects, does not discard short valid crop runs, and outputs single-subject crops only.
- YOLO person detection and ByteTrack produce scene-local track IDs. Automatic main selects one track per scene by size/stability/confidence. Custom appearance uses local CLIP paired text/image scores on up to three sampled crops per sufficiently observed track; the strict parser requires quoted descriptive text. Relative scores are not calibrated probabilities or proof of identity. Two similar outfits, hidden accessories, changed wardrobe, insufficient observations, a long clip exceeding the semantic sampling budget, or track fragmentation can block the job.
- Crop-first uses the largest exact-ratio source window. A constrained EMA moves the viewport toward the tracked geometry and ensures requested visibility when feasible. For flexible and balanced policies, if geometry makes the requested threshold impossible (for instance, a very wide close-up), it retains the maximum attainable box area and reports below-threshold frames. Strict 100% still blocks infeasible or estimated frames.
- Short missing runs are linearly interpolated between observations of the selected scene-local track, or held at the scene edge. The limit is min(15, max(1, floor(FPS × 0.5))) frames. Never interpolate across scene boundaries. Estimated boxes do not count as detected boxes or verified visibility. Longer missing runs or scenes without a requested track fail rather than silently switch to blur or another target.
- This is **appearance-based subject selection, not person re-identification**. It does not verify that the same individual appears in every scene, and does not reconstruct pixels outside the frame. No real model weights or user's full video were available during development. True full-video subject retention and viewing quality need your video test.
- The app preserves the original audio when present and runs existing media checks. Output may still cut off part of a person due to the narrow portrait window.

## What to inspect in the downloaded JSON

For crop-first output:
- `layout_counts.single_subject` must equal `media_verification.frames_verified`. No `fit_with_blur`.
- `crop_tracking_summary.detected_frames`, `interpolated_frames`, `edge_hold_frames` describe tracking evidence.
- `detected_below_requested_coverage` and `estimated_below_requested_coverage` explicitly distinguish insufficient coverage.
- `selected_tracks` identifies scene-local IDs; `semantic_selection.scenes` gives sampled candidate scores for appearance mode. Neither verifies identity.
- `media_verification.audio_preserved` should be true when source audio exists.

If processing stops, send the exact error and (if generated) the JSON report. Do not turn on blurred fit merely to hide the failure. If all crop frames render but the wrong subject is selected, inspect the appearance scores and scene selections.

## Regression tests

```powershell
python -m reframing_web_app.test_crop_first
python -m reframing_web_app.run_validation --report output/benchmarks/phase130_1_validation.json
```

The dedicated test suite verifies moving crop geometry, interpolation, edge hold, impossible coverage reporting, protection against tampered plans, long-gap/cut blocking, parser and model-path gating, and real 18-frame H.264 output including original audio. Synthetic track cache and mocked CLIP scores are used; actual YOLO/CLIP inference is not tested. The full test report is in this package.

## Revision / interview notes

**Definition — crop-first policy:** A reframing policy that prioritizes an aspect-ratio-constrained subject viewport over any full-frame fit layout, explicitly disclosing bounded estimates and coverage compromises.

**Definition — temporal interpolation:** Estimating missing geometry between two observations of the same scene-local track.

**Q: Why did the previous output appear as a landscape strip on a blurred portrait canvas?**
A: The old policy permitted full-source fit when a crop was infeasible or a valid crop interval was too short; scene-hold could apply that decision to an entire scene.

**Q: Why use both semantic matching and tracking?**
A: Semantic matching selects which observed track best matches the description. Tracking and crop planning produce a moving viewport; selection alone does not generate a crop.

**Q: Does the model prove that the same person is followed across cuts?**
A: No. Track IDs are scene-local and appearance scores are not verified identity. Similar clothing, occlusion and wardrobe changes are failure modes. The system reports or blocks uncertain cases rather than make a guarantee.

**Q: Why can 65% be reduced in this mode?**
A: The portrait crop can be narrower than the target. The explicit crop-first policy preserves maximum possible overlap without added background; strict 100% still blocks.
