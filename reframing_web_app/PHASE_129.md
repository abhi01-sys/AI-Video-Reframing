# Phase 129 — End-to-end validation

**What / why:** Sirf module pass hona enough nahi hai. Prompt -> interpretation -> video upload -> scene/subject plan -> render -> verified download aur failure paths ko ek saath test karna hai.

Run from project root:

```powershell
uv pip install -r reframing_web_app/requirements-dev.txt
python -m reframing_web_app.run_validation --report output/benchmarks/phase129_validation.json
```

Use a new JSON path for each test run. The runner executes geometry, parser, semantic selection, advanced layouts, API and full-workflow fixtures; mock DOM test additionally runs if Node is available. Records Python method counts/subtests, failures, skips and known limitations. Synthetic FFmpeg clips contain audio and pre-defined tracked boxes, not genuine YOLO detections. Tests exercise actual rendering/encoding/audio verification, but optional SAM/CLIP model and visual correctness require a real-video acceptance test.

Manual local acceptance checklist:
- Run web app and use test2.mp4 in each ratio, including 1:1 and 16:9.
- Inspect scene boundaries, crop/subject visibility, transitions and audio sync. Save report JSON and MP4.
- Select group/split on a clip actually containing two people; verify both panels.
- Use shirt-colour prompt on a clip where the attribute is visible; deliberately try the wrong colour; verify explicit failure instead of wrong target.
- Test phone/bench using local CLIP files and a short SAM mask clip (<=90 frames) with local weights. Review the actual model evidence/foreground mask; don't assume quality.
- Test a silent clip, incorrect MP4 and ambiguous instructions. Ensure no invalid result is downloadable. Clear successful and failed jobs.
- Keep server private, no cloud publishing yet.

**Formal definition:** End-to-end testing validates a complete user workflow through integrated components, including expected errors, integrity and externally observable behaviour.

**Interview:** Unit tests isolate small logic; integration/E2E tests exercise boundaries, media and API. Synthetic deterministic fixtures isolate output properties, but cannot prove real detector quality. Independently inspect human framing quality, not just verified dimensions.
