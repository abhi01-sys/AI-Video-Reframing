# Reframe Studio — local web app

**Phase 130.2: user-confirmed multi-reference scene tracking.** Start with [PHASE_130_2.md](PHASE_130_2.md) and open the new scene-review workspace at http://127.0.0.1:8000/review. No CLIP is required for guided review.

**Phase 130.1: crop-first subject tracking and custom appearance selection.** See [PHASE_130_1.md](PHASE_130_1.md) first for updated prompts, setup, policy and limitations. Phase 130: performance and local security hardening. See PHASE_127.md–PHASE_130.md for phase-specific setup, tests and limitations.

A browser interface for the validated Phase 123 geometric reframing pipeline: upload MP4, interpret a bounded English instruction or configure options manually, set crop visibility and camera smoothing, optionally allow blurred-fit fallback, process on CPU, preview a result in the chosen format, and download video plus JSON verification report. This build does not execute the full natural-language/semantic agent.

## 1. Install and run locally (Windows PowerShell)

Stop the previous server (Ctrl+C). Back up or rename the previous `reframing_web_app` folder and extract the new archive into your existing `AIVideoReframing` project root so it contains a new `reframing_web_app` folder. Your original project is left intact. From the project root and your existing activated `video-processing` Python environment:

```powershell
uv pip install -r reframing_web_app/requirements-app.txt
Test-Path yolo11n.pt
ffmpeg -version
ffprobe -version
```

If your environment uses pip instead of uv, use `python -m pip install -r reframing_web_app/requirements-app.txt`. The existing environment must also contain Ultralytics, CPU-compatible PyTorch, NumPy and OpenCV. The ZIP does not include model weights. If the YOLO weights are in another location, point to that existing local file before starting the server:

```powershell
$env:REFRAMING_MODEL_PATH = (Resolve-Path "yolo11n.pt").Path
```

If your current model is elsewhere, substitute its actual path above. Start:

```powershell
python -m uvicorn reframing_web_app.app:app --host 127.0.0.1 --port 8000 --workers 1
```

Open http://127.0.0.1:8000 in your browser. Stop the server with Ctrl+C.

## 2. First real-video validation

1. Upload `input/test2.mp4`.
2. Stay in Text instruction mode (default). Type: `Track the main person in 9:16 with crop-first tracking and responsive camera movement and flexible coverage and crop only.` Click **Interpret**.
3. Review the interpreted settings (including defaults and fallback permission). To change them, edit the prompt and interpret again, or select Manual settings. In manual mode choose a format, Flexible · 65%, 0.10 responsiveness, 15-frame run, then explicitly allow fallback if needed.
4. Select Generate reframed video. CPU tracking may take minutes.
5. Play the result, check faces, framing, scene transitions, audio sync, and download both the MP4 and JSON report.
6. Repeat on a video with multiple people or difficult tracking to inspect subject selection.

By default the source is not normalized or modified. If the source fails timing validation, you may explicitly ask for a 30 FPS working copy; frame duplication/drop or audio/container compatibility issues remain possible. The output report distinguishes the original source hash from the working-source hash.

Input limits: MP4; at most 80 MiB, 60 seconds, 1800 frames, 4 megapixels, and 60 FPS; square pixels and no rotation metadata. Some video/audio encodings will still be rejected. One job at a time. The app uses a temporary job directory, removes uploaded/working files and tracking cache after processing, and removes completed/failed jobs after one hour on subsequent API activity or periodic sweep, or when cleared. Normal shutdown removes the process temporary directory; abrupt termination may leave files behind. Downloads disappear on cleanup/restart, so save them first. Each job tracks independently by default; Phase 130 supports explicit opt-in temporary tracking reuse. Full-source fit skips tracking. See PHASE_130.md.

## 3. Run the included smoke tests

```powershell
uv pip install -r reframing_web_app/requirements-dev.txt
python -m reframing_web_app.test_instructions
python -m reframing_web_app.test_formats
python -m reframing_web_app.test_app
```

In the build environment, nine prompt-parser/API tests, five geometry/renderer tests and two application tests passed (16 Python test methods, with parameterized subtests). The application test encoded and verified five actual output MP4s (one manual job and four instruction-driven jobs) using a synthetic 18-frame clip with a simulated tracking cache and actual adaptive rendering (15 subject-crop frames / 3 blurred fit frames each), audio verification, source preservation and download. JavaScript syntax was checked. A dependency-free Node mock-DOM test verified review gating, applying controls, rejection of stale parse responses and manual mode. Actual browser interaction/layout and real YOLO inference on your footage remain unverified. Run the optional JS test with `node reframing_web_app/test_ui_state.js` if Node is installed.

## 4. Container deployment preparation

The Dockerfile is a CPU-only deployment recipe using Python 3.12 and FFmpeg. Dependencies are not version-locked yet. The image has not been built/tested in this environment. After your local run succeeds, with Docker installed and the model file available:

```powershell
docker build -t reframing-web reframing_web_app
$weights = (Resolve-Path "yolo11n.pt").Path
docker run --rm -p 127.0.0.1:8000:8000 --mount "type=bind,source=$weights,target=/models/yolo11n.pt,readonly" reframing-web
```

Open http://127.0.0.1:8000. Docker still binds to loopback on the host; this is private deployment only. Do not expose the current service directly to the internet.

For a public service, choose a host, add authentication/authorization and HTTPS, enforce request body limits and rate limits at a reverse proxy, add robust queueing, isolated process workers with timeouts and resource limits, persistent or deliberately ephemeral job state, automatic cleanup, logging/monitoring, and review model licensing and privacy requirements. Pin dependencies and run real-video integration tests on the target host. CPU-only hosting is suitable for low-volume testing; concurrent jobs require a different architecture. No external service has been deployed.

## Architecture and interview notes

Browser → FastAPI upload and validation → background job → YOLO/ByteTrack → visibility-aware layout and camera planning → adaptive renderer → FFmpeg mux and media verification → preview/download.

**What and why (Hinglish):** Ab raw Python scripts ko ek usable application me wrap kiya hai. User video upload karega, backend tracking aur cropping karega, aur final portrait video download hoga. Processing ko background job me rakha hai taaki web request ko blocking na banana pade.

**Formal definition:** An asynchronous job API accepts a request, returns a job identifier, and lets clients query its status while compute-intensive processing runs independently of the original request.

**Design decisions:** Separate app package keeps the previous experiments unchanged. The server only exposes structured geometric controls. Explicit fallback permission avoids silently introducing blur. In-memory job state plus one CPU job at a time is simple for a local single-user prototype, but cannot provide durable or scalable production queueing. Media integrity checks do not prove visual quality.

**Interview questions**
- Why FastAPI? A separate HTTP interface decouples the user interface from processing, with upload validation and job-status endpoints.
- Why a background job? Video inference and encoding are long-running CPU-bound work; clients should not need a single long-running request.
- Why one worker? The current queue and status live in process memory, and parallel inference would contend for CPU and RAM.
- Why use FFmpeg? For muxing, encoding and media verification; it preserves compatible source audio while video is reframed.
- Is this production ready? No. The local app needs real inference/visual validation, container verification and security/scalability hardening before public hosting.

## Phase 125: aspect-ratio engine

| Format | Width × Height |
|---|---|
| 9:16 | 1080 × 1920 |
| 16:9 | 1920 × 1080 |
| 1:1 | 1080 × 1080 |
| 4:5 | 1080 × 1350 |
| Custom | Even dimensions from 64 to 1920 each; total at most 2,073,600 pixels |

Geometry, policy validation, the FFmpeg rawvideo input, output dimensions, report and MP4 filename all use the same selected size. The web preview updates for the selected dimensions.

### Revision notes (what and why)
Pehle crop size 9:16 ke liye hard-coded tha. Ab output ka width/height select karne par crop planner source ke andar maximum possible exact-ratio viewport banata hai. Subject visibility aur smooth motion ke rules wahi hain. Isse subject ki image stretch nahi hoti.

**Formal definition:** Aspect ratio is the proportional relationship between image width and height. Given output dimensions W,H, reduce the ratio by g = gcd(W,H) to a:b. For a source of width S_w and height S_h, k = min(floor(S_w/a), floor(S_h/b)); the largest exact integer crop has dimensions (ka,kb). Position that crop with the existing subject visibility constraint and EMA smoothing. If k = 0, there is no exact integer crop: the planner either uses explicitly enabled fit-with-blur or abstains; it never stretches a requested-ratio crop. Fit-with-blur preserves the full source using contain/cover scaling with at most integer-pixel rounding.

Example: 1920 × 1140 source, 1:1 output -> 1140 × 1140 maximum source crop, then scale to 1080 × 1080.
For 4:5 -> 912 × 1140, then scale to 1080 × 1350.

### CLI (optional)
From the project root, the standalone integration pipeline also accepts the new dimensions.

```powershell
python -m reframing_web_app.backend.integrated_pipeline --source input/test2.mp4 --model yolo11n.pt --directory output/benchmarks/phase125_square --output-width 1080 --output-height 1080 --threshold 0.65 --allow-partial --allow-fallback --layout mixed
```

Choose a new output directory for each invocation. Default output dimensions remain 1080 × 1920 for backwards compatibility. Tracking caches contain source geometry independent of the chosen format, so the CLI can reuse a valid source-bound cache.

### Interview Q&A
- Why reduce the aspect ratio by GCD? It gives the smallest integer width/height pair having exactly the same proportion, so we can find the largest exact source viewport without stretching.
- How do different aspect ratios affect subject visibility? A narrower crop can remove more of a wide subject box, while a wider crop may retain it. Visibility is recomputed for each selected format; it is not assumed from the portrait result.
- Why require even output dimensions? H.264 with yuv420p chroma subsampling needs even width and height for compatible encoding in this pipeline.
- Why restrict total output pixels? This keeps local CPU rendering memory and compute manageable. These are design limits, not a universal video-format restriction.
- Does this execute a semantic agent yet? No. This phase adds geometry and format selection to the single-subject pipeline. Phase 126 adds a bounded text instruction interface but not the full semantic agent.

## Phase 126 — Natural-language instruction interface

**What and why (Hinglish):** Pehle user ko aspect ratio, alpha, visibility threshold aur fallback manually set karna padta tha. Ab supported English instruction se parser exact settings banata hai. Generate karne se pehle user review karta hai. Agar instruction unclear, contradictory ya current engine ke bahar hai, app error deta hai; woh quietly ignore nahi karta.

**Formal definition:** Intent parsing converts natural-language input within a defined command domain into a validated machine-readable configuration. This phase uses an offline deterministic grammar (regex-based clause recognition with full input consumption), not an LLM, not free-form semantic understanding, and not visual-language reasoning.

### Supported prompt clauses

| Intent | Example | Interpretation |
|---|---|---|
| Output aspect ratio | Convert the video to 1:1 | 1080 × 1080 |
| Output dimensions | Reframe to 1280x720 | 1280 × 720 |
| Subject | Track the main person | Automatic primary-person selection per scene (not identity recognition) |
| Crop layout | Using a single subject crop | Existing single-subject geometry policy |
| Coverage | flexible coverage / balanced coverage / strict coverage | 65% / 85% / 100% |
| Motion | very smooth camera movement / smooth camera movement / responsive camera movement | alpha 0.05 / 0.10 / 0.35 |
| Exact motion | camera responsiveness 0.25 | alpha 0.25; 0.05 increments |
| Crop interval | minimum crop interval 20 frames | 20 consecutive frames |
| Background | no background effect | No blurred fit fallback |
| Conditional background | allow blurred fit fallback | Full-frame blurred fit permitted when crop is infeasible |
| Transitions | mixed layout / hold one layout per scene | Mixed / scene-hold (requires explicit fallback permission) |
| Timing | keep original FPS / create a 30 FPS working copy | Original / explicitly normalized working copy |
| Audio | preserve original audio | Existing packet-preserving audio path if audio is present |

Standalone portrait/vertical means 9:16; landscape/horizontal means 16:9; square means 1:1. For another ratio, give exact even dimensions within the Phase 125 CPU limits. Combine clauses with commas, semicolons, "and", "with", "using", or a supported phrase boundary. Maximum 500 characters.

Copyable examples:
- Track the main person using a single subject crop in 9:16 format with smooth camera movement and no background effect.
- Convert the video to 1:1 with smooth camera movement and allow blurred fit fallback.
- Convert the video into 4:5 with balanced coverage, hold one layout per scene and allow blurred fit fallback.
- Reframe to 1280x720 with responsive camera movement, minimum crop interval 20 frames and preserve original audio.

If no clause specifies a setting, explicit defaults are 9:16, 65% coverage, alpha 0.10, minimum run 15, mixed layout, **no** blur fallback and **no** normalization. The review tells the user which settings were defaulted. Without allowed fallback, missing/infeasible geometry can block full-video output. The parser does not promise a crop will be feasible before tracking.

In Phase 126 unsupported instructions such as "track the person wearing red", "track two people", "blur background throughout", "add captions", "remove audio", "zoom in" and "track active speaker" are rejected. It also rejects incompatible choices such as "9:16 and 16:9" and "no blur and allow blurred fit fallback". This is intentionally a narrow English grammar, not support for arbitrary paraphrases. Phase 127 adds a bounded local visual selector (see PHASE_127.md); advanced layouts/effects follow in Phase 128.

### Architecture and API contract

`Prompt -> POST /api/instructions/parse -> validated configuration + explicit/default fields -> review -> POST /api/jobs (multipart) -> server reparse and exact config match -> existing renderer.`

The parse endpoint accepts JSON with only `instruction`. It performs no tracking or rendering, works without loaded model weights, and returns 422 on unsupported text. The job endpoint requires `input_mode=instruction`, the instruction, and matching settings. Manual mode remains backward compatible and cannot contain a prompt. Editing a prompt invalidates its preview; stale responses are discarded. The browser does not mark a prompt approved until interpretation succeeds, and pressing Generate explicitly submits the reviewed settings. The job endpoint independently validates the instruction and form; it is not a signed proof of human review.

The final verification report records input mode, parser version, explicit/default fields, instruction SHA-256 and applied config. The raw text is not retained in the report or session storage. The parser runs locally with no API key and no external model request. Source processing limits remain 80 MiB and 60 seconds; output is a diagnostic result.

### Interview Q&A
- Why use a structured configuration instead of executing the prompt directly? It lets the renderer receive validated, typed settings without interpreting free-form text or executing arbitrary commands.
- Why full input consumption? Partial keyword matching can silently ignore negation or unsupported instructions. Unrecognized words and conflicts block execution.
- Why reparse on the job endpoint? Client-provided settings are untrusted; the server verifies they match the actual instruction and are within policy.
- Why show defaults and require review? An instruction may be incomplete. Defaults should be visible, especially fallback/normalization permissions.
- Is this an LLM or a full AI agent? No. It is a CPU-light deterministic restricted parser. The existing YOLO/ByteTrack geometry pipeline executes the approved settings. Semantic target identification and reasoning require Phase 127.
