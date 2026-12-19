# Phase 130.2 — User-confirmed multi-reference scene tracking

## What and why (Hinglish)

Music video mein subject ke kapde, pose aur camera angle scene change hone par alag ho sakte hain. Sirf ek text description use karne se wrong person select ho sakta hai. Agar YOLO/ByteTrack detection bhi miss kare, CLIP matching ke paas enough evidence nahi hota.

New **Scene-by-scene subject review** workflow mein har scene mein target khud confirm karo. Agar detection box available hai, us track ko select karo. Nahi hai to visible person ke around manual reference rectangle draw karo. Backend selected track aur short geometry gaps se camera viewport banata hai. Blur fit kabhi use nahi hota.

This is a cumulative local-web-app update to Phase 130.1. The existing prompt and manual settings workspace is still available.

## 130.2.1–130.2.6 implementation

| Subphase | Delivered |
|---|---|
| 130.2.1 | Source-bound scene discovery and detection preview, including scenes with no tracks |
| 130.2.2 | Explicit scene-level selection references; no cross-cut identity inference |
| 130.2.3 | User-confirmed track ID switches inside a scene |
| 130.2.4 | Manual bounding-box keyframes and bounded gap interpolation/edge holding |
| 130.2.5 | Dedicated reference-review UI and source-bound API with retryable gap validation |
| 130.2.6 | Crop-only rendering, audio/media verification, provenance report and regression tests |

## Installation (Windows PowerShell)

1. Stop the old server with Ctrl+C, save any prior output, and back up the existing `reframing_web_app` directory.
2. Extract this archive in the existing `AIVideoReframing` project root. The archive contains a new `reframing_web_app` folder; do not mix old and new files.
3. Activate your existing `video-processing` environment, which should already have Ultralytics, CPU PyTorch, OpenCV, FastAPI and FFmpeg. No extra model or package is required for the new guided review workflow. If app requirements are missing, run:

```powershell
uv pip install -r reframing_web_app/requirements-app.txt
```

4. Ensure your YOLO weights file exists:

```powershell
Test-Path yolo11n.pt
```

If the model is stored elsewhere, use its actual location:

```powershell
$env:REFRAMING_MODEL_PATH = (Resolve-Path "yolo11n.pt").Path
```

5. Start the server:

```powershell
python -m uvicorn reframing_web_app.app:app --host 127.0.0.1 --port 8000 --workers 1
```

6. Open http://127.0.0.1:8000/review and press Ctrl+F5 if you previously loaded this app. Or open the main page and click **Scene-by-scene subject review**.

The new workflow **does not require CLIP**. Its selections are made explicitly by the user. The Phase 130.1 prompt workspace still supports configured local CLIP for appearance descriptions.

## How to use your music video

1. Upload your original MP4. Choose 9:16, Flexible coverage and Responsive camera. Click **Analyze video**.
2. After tracking, every detected scene appears in the left list. Select Scene 1. On the preview, click the tracked rectangle surrounding your target, or choose its numbered Track button. You can move the frame slider to view a more representative moment.
3. Select Scene 2. Confirm the person in the brown/blue checked coat. Because *you* select the person for this scene, their outfit may differ completely from Scene 1.
4. If no track boxes appear, click **Draw manual box** and drag a rectangle around the visible subject. The app stores that reference at the exact displayed frame.
5. Repeat for every scene. If ByteTrack changes IDs within a scene, navigate to the frame where the new ID starts and confirm that new track. The first selected track applies from the start of that scene; a later selected track begins at its explicit reference frame. A manual keyframe overrides geometry only on its exact frame.
6. Click **Render subject crops**. If a long missing interval is reported, the app keeps the selections, opens the candidate scene and jumps to a suggested frame. Confirm another track or draw another box there. Repeat until all gaps are resolved.
7. Preview, download the MP4 and download the report.

**If the target is absent:** do not draw a fake box on an unrelated person. This version requires the user to define a visible target for each scene and does not silently substitute a different subject. If a shot has no target, it must be trimmed externally or a future explicit absent-target policy must be added. If the target is present but missed, manual references or new track selections can bridge the issue.

## Design and algorithm

- Source-bound cache (YOLO + ByteTrack) → scene groups → exact indexed JPEG preview with detected boxes → user-confirmed anchors → deterministic per-scene geometry → aspect-ratio-constrained EMA → source-preserving renderer → FFmpeg media/audio verification.
- A detector anchor contains original frame ID, scene ID and a detected track ID belonging to the displayed frame. The selected track is never inferred from a person's face or another scene.
- A manual anchor stores integer source pixel XYXY coordinates from the user-drawn rectangle; it is not a detector result.
- First selected track per scene extends from that scene's beginning. An additional track selection switches to the chosen ID from that reference frame. Before selecting a new ID, ensure it belongs to your intended subject. IDs can be reused between scenes; no identity is inferred from equal IDs.
- Short unobserved intervals use linear interpolation between known geometry, or edge holding within the same scene. The maximum consecutive missing run is min(15, max(1, floor(FPS × 0.5))). Longer gaps fail planning with exact range and a suggested frame. No interpolation across scene cuts. This is bounded geometry estimation, not optical-flow tracking, automatic face recognition or a new learned detector.
- The viewport has the exact requested aspect ratio and is constrained to preserve requested coverage where possible. Flexible/balanced coverage is best effort when the source subject box is wider than the crop. No background blur or full-source fit is used.
- User-confirmed targets are not proof of correct identity; track IDs may still drift or swap inside a shot. Review visual output and add/change references if necessary.
- The source video is retained locally for the two-stage review. Unrendered reviews expire after one hour from analysis completion or are deleted when cleared. Results are temporary. No external upload, no multiple public users, no production deployment.

## Report interpretation

- `layout_counts.single_subject` equals `media_verification.frames_verified`; no fit layouts.
- `crop_tracking_summary.detected_frames` counts frames supported by the selected actual track, not manual boxes.
- `manual_anchor_frames`, `interpolated_frames`, `edge_hold_frames` record the other types of geometry evidence.
- `detected_below_requested_coverage` and `reviewed_or_estimated_below_requested_coverage` distinguish geometry compromises.
- `selected_tracks` records each scene's confirmed track segments; `anchors` records exact reference frames and geometry. `identity_verified` and `visual_quality_verified` are false.
- `media_verification.audio_preserved` is true for preserved source audio. Source SHA256 is recorded, and frame count/dimensions/timestamps are validated.

## Tests

```powershell
python -m reframing_web_app.test_review_selection
python -m reframing_web_app.run_validation --report output/benchmarks/phase130_2_validation.json
```

Optional JavaScript state test:

```powershell
node reframing_web_app/test_review_ui.js
```

The essential synthetic tests verify a one-observation track, a scene with zero detection evidence, user-confirmed ID changes, source-bound anchor validation, bounded long-gap recovery, renderer rejection of modified plans, an actual JPEG frame preview, real MP4 rendering, audio preservation and cleanup. A mock UI test exercises the workflow including a failed planning submission and adding more anchors. The optional Playwright test may be run if a working Chromium installation exists; it was not verified here because the build environment did not have a functioning Chromium binary. No real YOLO inference on your footage was performed here.

## Revision notes and interview Q&A

**Definition — Human-in-the-loop subject selection:** An interaction where users explicitly confirm which observed subject is the desired target, supplying corrective references when automatic evidence is insufficient.

**Definition — Keyframe-based geometry interpolation:** Deterministic estimation of intermediate bounding boxes from reference geometry at known frames.

**Q: Why did the previous semantic selector fail?**  
A: It required multiple reliable tracked observations in each scene before calculating appearance scores. A detector or tracker miss prevented scoring even with a good text prompt.

**Q: How does the new workflow handle wardrobe changes?**  
A: It avoids inferring identity from wardrobe similarity. The user independently confirms each scene's target, assigning potentially different local tracking IDs.

**Q: What is the difference between detection, tracking and reframing?**  
A: Detection finds people; tracking links observations through time; reframing computes a moving viewport. A valid video encoding does not prove that the correct person was tracked.

**Q: Why distinguish manual annotations from actual detections?**  
A: We must not inflate measured detection or subject-visibility metrics. A user box and an interpolated box have different evidentiary quality from detector observations.

**Q: What are the trade-offs?**  
A: Human references cost interaction time, but they are robust against description mismatch and can recover short missing intervals without pretending to identify someone automatically. Long missing intervals, complete absence, rough cut detection, or track swaps may need more manual work.

**Q: What should be developed next?**  
A: Evaluate your real edited clip, inspect actual detection counts and scene cuts, quantify reference workload, and improve partial-person detection, scene-cut detection, or tracking continuity based on observed failure cases. Do not claim automatic persistent identity tracking from these tests.
