# Installation and local execution

## Requirements

- Python 3.12 recommended for a new environment; an existing compatible Python/Ultralytics/torch environment can be reused.
- CPU-compatible PyTorch and torchvision.
- Local applications `ffmpeg` and `ffprobe` on PATH ([FFmpeg downloads](https://ffmpeg.org/download.html)).
- Local YOLO11n person-detector weights file `yolo11n.pt`. The app itself does not download weights automatically.
- Internet only for installing packages or explicitly obtaining optional models; video processing and preview are local.

The README uses `uv`. You can alternatively use a normal Python virtual environment with `python -m pip install ...` if pip is installed. Do not install a second environment over your working one unnecessarily.

## Windows PowerShell

From the repository root:

```powershell
uv venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install -r reframing_web_app/requirements-cpu.txt
uv pip install lap
ffmpeg -version
ffprobe -version
```

If the project uses an existing activated environment, skip the environment creation and activation commands. If your shell blocks script activation, use `.venv\Scripts\python.exe` directly or your existing environment; there is no need to disable machine-wide execution policy.

Use the actual local model path, for example when `Test-Path yolo11n.pt` is true:

```powershell
$env:REFRAMING_MODEL_PATH = (Resolve-Path "yolo11n.pt").Path
```

If you do not yet have the weights, intentionally download the Ultralytics model from within the project root:

```powershell
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
$env:REFRAMING_MODEL_PATH = (Resolve-Path "yolo11n.pt").Path
```

## Linux or macOS

Use installed FFmpeg/FFprobe. Run from the repository root:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r reframing_web_app/requirements-cpu.txt
uv pip install lap
ffmpeg -version
ffprobe -version
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
export REFRAMING_MODEL_PATH="$(pwd)/yolo11n.pt"
```

If a platform requires a dedicated PyTorch wheel, use the appropriate CPU install instructions from [PyTorch](https://pytorch.org/get-started/locally/). Dependency versions are not fully pinned; package compatibility should be checked with your selected Python/platform.

## Start the server

```bash
python -m uvicorn reframing_web_app.app:app --host 127.0.0.1 --port 8000 --workers 1
```

Visit [http://127.0.0.1:8000/review](http://127.0.0.1:8000/review) for the guided workflow or [http://127.0.0.1:8000](http://127.0.0.1:8000) for supported text instructions.

The service is deliberately local-only. Do not expose it directly on a public IP, share tokens or run multiple workers without redesigning admission and job state.

## Optional CLIP setup

Only needed for supported CLIP semantic targets and custom text descriptions in the prompt workspace. The scene review workflow does **not** need CLIP.

```powershell
uv pip install -r reframing_web_app/requirements-semantic.txt
python -c "from transformers import CLIPModel, CLIPProcessor; m='openai/clip-vit-base-patch32'; p='models/clip-vit-base-patch32'; CLIPModel.from_pretrained(m).save_pretrained(p); CLIPProcessor.from_pretrained(m).save_pretrained(p)"
$env:REFRAMING_CLIP_PATH = (Resolve-Path "models/clip-vit-base-patch32").Path
Test-Path "$env:REFRAMING_CLIP_PATH/config.json"
```

The download can be substantial; cached weights may be reused. Restart Uvicorn after changing environment variables. On Linux/macOS, set `export REFRAMING_CLIP_PATH="$(pwd)/models/clip-vit-base-patch32"`. Do not commit downloaded model files.

The optional SAM foreground effect requires separately supplied compatible local weights and `REFRAMING_SAM_PATH` pointing to that actual file. It is not required by the guided workflow.

## Inputs, results and diagnostics

- MP4 up to 80 MiB, 60 seconds, 1,800 frames, 60 FPS and four megapixels per frame. Video must have supported constant timing, square pixels and no rotation metadata. If variable timing fails, use the explicit 30 FPS working-copy option; it can change the working video timeline and preserves the original upload separately during processing.
- Scene review: pick a track or manually draw a subject box in every scene. Where a long gap is reported, use the suggested frame and add a new reference. Select only a visible subject; the app cannot recover an absent person.
- Download the MP4 and JSON report before clearing the session or stopping the server. Temporary review/output jobs expire.
- If the backend reports that local model files are missing, verify the *actual* path using `Test-Path`, rather than using a placeholder path literally.
- When CPU inference is slow, validate a short clip first, use the nano detector and avoid the optional expensive mask effect.

## Developer tests

```powershell
uv pip install -r reframing_web_app/requirements-dev.txt
python -m reframing_web_app.test_review_selection
python -m reframing_web_app.run_validation --report output/benchmarks/phase130_2_validation.json
node reframing_web_app/test_review_ui.js
```

Node is optional. Use a fresh report filename. The fixture tests verify media and planner behavior without real detector weights. Review the full documentation in `reframing_web_app/PHASE_130_2.md` before changing policy thresholds.
