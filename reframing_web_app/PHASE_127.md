# Phase 127 — Semantic subject selection

**What / why:** Ab user red shirt ya phone holding person ko select kar sakta hai. Scene ke detected tracks se bounded visual evidence sample hota hai, aur ambiguity hone par agent guess nahi karta.

This phase reuses the Phase 123–126 source-bound YOLO/ByteTrack, scene planner and renderer. The historical Ollama agent wrappers reference missing modules (evidence pipeline, orchestrator, Ollama provider, camera generator, validator); this package does not claim that unrelated historical stack is integrated. The supported local semantic selection path is new.

- English prompts: `Track the person wearing a red shirt in 1:1 with allow blurred fit fallback` (or use the subject selector). Supported shirt colours: red, orange, yellow, green, blue, white, black.
- For clothing, sample up to three frames per scene-local track (minimum two). Use central torso HSV pixel fractions. Require mean >= .35, two samples >= .35 and runner-up margin >= .15. A full source fit is not permission to select a different person. Ambiguity blocks the job.
- For `Track the person holding a mobile phone in 9:16` or `Track the person sitting on a bench in 9:16`, an optional local CLIP model compares two text descriptions per crop (relative softmax; not calibrated confidence). Require .60 and .08 margin. It is not Grounding DINO, object localization, identity re-identification, or active-speaker detection.
- For CLIP install `uv pip install -r reframing_web_app/requirements-semantic.txt` into your existing CPU PyTorch environment. Set `$env:REFRAMING_CLIP_PATH = "C:\\path\\to\\local-CLIP-model-directory"` before starting Uvicorn. The directory needs locally downloaded CLIP model/processor files. No download is performed by the app. These model paths are server-controlled, not accepted from browser input.
- The source-bound per-scene overrides and evidence are passed into the existing planner and report; no cross-cut identity claim. Sample budget: 96 crops / 48 distinct frames. Missing or ambiguous evidence, tiny crops and exceeded budget block processing. Scores are heuristic and cannot prove visual accuracy.
- The included real FFmpeg/Pillow colour fixture uses synthetic tracked boxes, not real YOLO tracks. Optional CLIP inference must be tested locally. The earlier deterministic prompt grammar remains bounded.

**Formal definition:** Semantic subject selection ranks tracked candidates by visual evidence related to the user-specified attribute, rather than selecting a subject by geometry alone.

**Interview:** Why sample rather than score every frame? Reduces CPU inference, but may miss brief events. Why multiple samples and runner-up margin? Reject weak or ambiguous evidence. Why scene-local tracks? ByteTrack IDs are not identity guarantees across cuts. Why HSV and CLIP? HSV is quick for simple colours; CLIP supports limited text-image comparison. Neither proves identity; use manual review.
