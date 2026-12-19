# Phase 128 — Advanced layouts and background effects

**What / why:** Ab portrait single crop ke alawa two-person group, split screen aur full-source fit bhi choose kar sakte hain. Har layout ka geometry separately verify hota hai.

| Prompt clause | Behaviour |
|---|---|
| group crop / track two people | Rank two scene-local tracks by stable detection/size/confidence; require full containment of both in one exact-ratio crop |
| split-screen layout | Stable scene-local left-to-right ordering; tiles side-by-side in landscape, stacked in portrait/square; exact-ratio crop and visibility constraint per tile |
| fit full source with blur | Always retain complete source with blurred padding |
| fit full source with black bars | Always retain complete source with black padding |
| blur background using a box mask | Approximate background blur behind selected bbox(es) |
| blur background using SAM | Optional segmentation mask from locally installed SAM weights |

Examples:
- `Convert the video to 16:9 with group crop and smooth camera movement and allow blurred fit fallback.`
- `Convert the video to 9:16 with split-screen layout and allow blurred fit fallback.`
- `Convert the video to 4:5 with fit full source with black bars.`
- `Track the person wearing a red shirt in 1:1 with blur background using a box mask.`
- `Convert the video to 9:16 with blur background using SAM.`

Group crop uses the union of two boxes and requires 100% containment; split uses the selected visibility threshold per child viewport. When detections are missing/infeasible or runs are too short, only explicitly permitted blurred fit can substitute. Otherwise the output is blocked. No silent dropping of one person. Group/split automatically rank two people, not semantic multi-person identities. Full-source fit is explicit, not fallback. The earlier single-subject semantic target can combine with single-crop box/SAM blur; it cannot combine with group/split or full-source fit. Foreground effects cannot combine with fallback: that would silently skip the requested effect.

SAM setup: set `$env:REFRAMING_SAM_PATH = (Resolve-Path "sam2.1_t.pt").Path` to your actual existing weight file before starting the server. Uses Ultralytics SAM bounding-box prompts on CPU; requires each selected box to have a nonempty mask, clips mask to box and composites sharp foreground against blur. 90-frame CPU cap, one or two subjects; missing masks block rendering. No automatic model download. Actual SAM invocation hasn't been tested here (no weights/Ultralytics); use a short clip locally. Box masks are approximate geometry, not segmentation; neither effect removes/replaces the background.

**Formal definitions:** Group crop uses a source viewport containing selected subjects. Split screen independently crops and maps each selected subject to disjoint output tiles. Foreground compositing uses an opacity mask to blend a sharp source with a blurred source.

**Interview:** Why not crop the union with ordinary 65% threshold? It could retain 65% of union area but lose a smaller person, so group crop uses full union containment. Why independent tile ratios? Each tile needs undistorted geometry. Why separate blur fallback and foreground blur? One retains full source and pads; the other masks within a crop. Why bound SAM frames? CPU cost is high.

Automated verification: four advanced tests, including five real synthetic MP4 encodes and source/audio/dimension checks, plus mocked SAM mask composition. Real detection, model inference and subjective framing quality are pending on your machine.
