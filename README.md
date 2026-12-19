# AI Video Reframing

**A CPU-compatible computer vision system for converting landscape footage into subject-aware portrait, square and landscape outputs.**

![Python](https://img.shields.io/badge/Python-3.12-blue) ![Computer Vision](https://img.shields.io/badge/Computer%20Vision-YOLO%20%2B%20ByteTrack-teal) ![FastAPI](https://img.shields.io/badge/FastAPI-local%20app-009688) ![Release](https://img.shields.io/badge/Phase-130.2-7C3AED) ![License](https://img.shields.io/badge/License-AGPL--3.0-orange)

A conventional center crop does not know which person matters. This project combines object detection, temporal tracking, scene-aware subject selection, aspect-ratio-constrained camera planning and verified media rendering. The latest human-guided workflow lets a user confirm a subject separately in each scene, including shots where clothing changes or detection is temporarily unavailable.

**Maintainer:** Abhishek Nagar · B.Tech Artificial Intelligence

## Demo

![Original animated source, baseline replay, and reference-guided 9:16 crop](docs/demo/comparison.gif)

[Full comparison video](docs/demo/comparison.mp4) · [Original source](docs/demo/source_animation.mp4) · [Baseline crop](docs/demo/baseline_crop.mp4) · [Reference-guided crop](docs/demo/guided_crop.mp4) · [Demo evidence](docs/demo/demo_report.json)

The demonstration is an original, programmatically animated 6-second clip. Both planners use the same synthetic detection geometry; target A changes clothing and shot, while the larger distractor B remains visible. The actual Phase 130.2 crop planner and FFmpeg renderer produce the guided output. Scene 2 uses programmatically placed manual reference boxes. **This is a controlled geometry and rendering demonstration, not evidence of real YOLO detection, automatic person identification or real-world accuracy.** No third-party film footage is included.

## Key features

| Feature | Implementation |
|---|---|
| Person detection and tracking | Local YOLO11n + ByteTrack on CPU |
| Scene-aware planning | Frame-difference shot boundary heuristic and scene-specific target selection |
| User instructions | Deterministic parser for supported aspect ratios, layouts, coverage and smoothing |
| Optional semantic targets | Colour/action and custom appearance matching with local CLIP where required |
| Latest guided workflow | Per-scene tracked ID confirmation, manual bounding boxes and explicit in-scene ID changes |
| Dynamic camera | Exact-ratio viewport, constrained exponential moving average and bounded interpolation |
| Layouts | Single subject, group, split screen, explicit fit; optional foreground blur where compatible |
| Multiple formats | 9:16, 16:9, 1:1, 4:5 and supported custom even dimensions |
| Crop-first mode | True crop frames only; short missing-geometry estimates, long gaps reported instead of silently adding blur |
| Media integrity | Source hashing, frame count, dimensions, timing and encoded audio packet checks |
| Local application | FastAPI, browser UI, CPU job limits, temporary job storage and downloads |

The instruction parser is intentionally bounded; it is **not** an unrestricted LLM agent. Optional models are separately configured. Human-confirmed references do not establish cross-scene biometric identity.

## Architecture

![Data flow showing media preflight, YOLO and ByteTrack, automatic and guided planning branches, geometry validation, rendering, and media verification](docs/architecture.png)

[Architecture source](docs/architecture.dot) · [Technical design and limitations](docs/TECHNICAL_NOTES.md)

### Pipeline

1. **Input validation:** verify media timing, frame count, dimensions, source fingerprint and limits.
2. **Evidence acquisition:** run scene scoring and tracked person detections; bind detections to source SHA-256.
3. **Target selection:** choose a scene-local track automatically, use supported appearance matching, or review frames and confirm references manually.
4. **Camera planning:** solve viewport constraints and smooth motion without crossing cuts; distinguish detected, manual and estimated geometry.
5. **Render and verify:** crop/compose frames, encode H.264, preserve original audio when present, and verify media before publishing the result.

## Getting started

The current app is in `reframing_web_app/` (Phase 130.2). Start from the repository root. Python 3.12 is a practical fresh-environment choice; the original development environment used CPU-only Python tooling on Windows. A working local YOLO weights file, FFmpeg and FFprobe are required for tracked video jobs.

### Windows PowerShell

If your project environment is already activated, reuse it. Otherwise, with [uv](https://docs.astral.sh/uv/) installed:

```powershell
uv venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install -r reframing_web_app/requirements-cpu.txt
uv pip install lap
```

Verify media tools and provision the YOLO weights if needed:

```powershell
ffmpeg -version
ffprobe -version
Test-Path yolo11n.pt
```

If the weights are not already present, explicitly obtain them using the local Ultralytics installation (may require internet):

```powershell
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
$env:REFRAMING_MODEL_PATH = (Resolve-Path "yolo11n.pt").Path
```

Start the local server:

```powershell
python -m uvicorn reframing_web_app.app:app --host 127.0.0.1 --port 8000 --workers 1
```

- **[Scene review](http://127.0.0.1:8000/review):** recommended for a specific subject across edited shots. No CLIP required.
- **[Prompt workspace](http://127.0.0.1:8000):** supported text instructions and manual settings.

For model paths, optional CLIP, Linux/macOS commands and troubleshooting, see [INSTALLATION.md](docs/INSTALLATION.md). Refer to the app's own phase documentation for lower-level configuration.

### Example prompt (automatic mode)

```text
Track the main person in 9:16 with crop-first tracking and responsive camera movement and flexible coverage and crop only.
```

For a specific target whose appearance changes, switch to scene review: upload → analyze → select a track or draw a manual reference in each scene → add references where a gap is reported → render.

## Benchmarks

### Historical matched-frame replay (Phase 122)

The archived experiment replayed baseline and adaptive crop policies over the **same cached YOLO/ByteTrack detections** on three clips (851 source frames; not every frame has a selected reference). The results measure geometric coverage of tracker-derived reference boxes, not independent identity accuracy. All values below are macro means over eligible clips; paired sample counts differ by variant.

| Policy | Matched frames | Baseline coverage | Adaptive coverage | Δ (pp) | Crop share | Renderable share |
|---|---:|---:|---:|---:|---:|---:|
| Flexible mixed | 713 | 75.34% | 83.31% | +7.97 | 69.14% | 100% |
| Flexible, no fallback | 534 | 78.68% | 78.90% | +0.22 | 69.14% | 69.14% |
| Flexible, no smoothing | 713 | 75.34% | 83.96% | +8.63 | 69.14% | 100% |
| Flexible scene-hold | 713 | 75.34% | 100.00% | +24.66 | 0.00% | 100% |
| Balanced mixed | 99 | 94.15% | 93.43% | −0.72 | 9.09% | 9.09% |
| Strict mixed | 42 | 97.74% | 100.00% | +2.26 | 3.86% | 3.86% |

**Key finding:** scene-hold reached 100% box coverage because it used full-source fit rather than true crops. Flexible mixed improves overall geometric coverage, but on matched crop-only frames the change is just +0.22 percentage points. This limitation motivated the later crop-first and reference-guided designs, rather than a claim of universal tracking improvement.

[Full benchmark protocol, results and caveats](docs/BENCHMARKS.md) · [Historical aggregate CSV](docs/evidence/historical_benchmark.csv) · [Anonymized evidence extract](docs/evidence/historical_benchmark_extract.json)

### Phase 130.2 validation

| Verification | Result |
|---|---:|
| Python regression tests | 40/40 passed |
| JavaScript mock-DOM state tests | 2/2 passed |
| New original demo | 144 frames at 24 FPS |
| Reference-guided actual crop frames | 144/144 |
| Blurred-fit frames in demo | 0 |
| Original demo audio | Verified preserved |

The test suite uses synthetic tracking fixtures; the demo exercises real encoding and audio verification. Real-model inference, actual browser visual testing and independently annotated real-video identity accuracy have not been certified in the development environment. [Validation evidence](docs/evidence/phase130_2_validation.json).

## Reproduce the original demo and tests

From the project root:

```powershell
python scripts/generate_portfolio_demo.py --directory output/portfolio_demo
uv pip install -r reframing_web_app/requirements-dev.txt
python -m reframing_web_app.run_validation --report output/benchmarks/phase130_2_validation.json
```

Use a new output directory and report path each time. The demo generator requires only Pillow, FFmpeg/FFprobe and the current app code for its synthetic planner replay; model inference is not run. Install Node.js separately if you want the JavaScript state tests.

## Repository layout

```text
AI-Video-Reframing/
├── reframing_web_app/
│   ├── app.py                   # FastAPI job and review API
│   ├── backend/                 # Tracking, selection, planning, media verification
│   ├── static/                  # Prompt and guided review browser UI
│   ├── requirements-*.txt
│   └── test_*.py                # Regression tests
├── docs/
│   ├── architecture.png
│   ├── demo/                    # Original synthetic media and evidence
│   ├── evidence/                # Anonymized historical benchmark and test reports
│   ├── INSTALLATION.md
│   ├── BENCHMARKS.md
│   └── TECHNICAL_NOTES.md
├── scripts/
│   └── generate_portfolio_demo.py
├── LICENSE
└── README.md
```

The research and benchmark modules from earlier phases may also be retained in the repository when they are present in your local checkout.

## Limitations and roadmap

- **Automatic identity consistency:** scene-local IDs and appearance scores are not proof that one person is selected across cuts. The guided workflow requires explicit confirmations.
- **Missing detections:** bounded interpolation/edge holding estimates a location; it does not recover actual occluded pixels. Long gaps require additional references or a supported future absent-target policy.
- **Coverage versus crop:** very wide subjects may not fit a narrow portrait view; relaxed coverage is best effort and strict constraints can block render.
- **Scene segmentation:** the current frame-difference heuristic may miss subtle cuts or split fast motion.
- **CPU latency:** short clips are targeted; real-model speed depends on input resolution, hardware and selected effects.
- **Validation:** independent ground-truth labeling, real-video user studies and additional multi-shot benchmarks are needed.
- **Production:** public deployment, authentication, concurrency/isolation, observability, dependency pinning and license review remain future work.

See [TECHNICAL_NOTES.md](docs/TECHNICAL_NOTES.md) for the technical roadmap and design rationale.

## Responsible use and license

Process and publish only footage you own or have permission to use. Do not commit private uploads, generated user outputs, personal data, model weights, caches or credentials. Included demo assets are original synthetic fixtures generated by this repository's script.

The proposed open-source license for the project's original contributions is [GNU AGPL-3.0-only](LICENSE), selected to align with Ultralytics' published open-source licensing guidance. See [third-party notices](THIRD_PARTY_NOTICES.md). Review ownership and applicable dependency/model terms before public release; this repository is a research prototype, not a commercial deployment certification.

## Contributing

Issues and pull requests are welcome for new test fixtures, geometry validation, tracking recovery and runtime improvements. Please include a reproducible configuration, relevant frame-level evidence, and test results.
