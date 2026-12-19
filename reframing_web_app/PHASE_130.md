# Phase 130 — CPU optimization and local security hardening

**What / why:** Har video format ke liye YOLO repeat karna unnecessary CPU cost ho sakta hai. Full-source fit mein tracking ki zarurat nahi; repeat local jobs ke liye explicit opt-in cache use kar sakte hain. Uploads aur heavy jobs ko bound kiya hai, taaki local laptop par uncontrolled workload na chale.

## Performance
- Explicit full-source black or blurred fit now skips YOLO completely. Only source timeline verification and rendering run. Such jobs can operate without YOLO weights (FFmpeg/FFprobe still required).
- Optional reuse of source-bound track cache across repeated jobs. Off by default to minimize retention. To enable in PowerShell:
  ```powershell
  $env:REFRAMING_REUSE_TRACKS = "1"
  ```
  Restart server; source hash and model weights hash identify the cache, and the existing cache loader validates source timeline/provenance. It contains detection geometry, not raw source frames. Stored inside the process temporary directory; 10-minute TTL, max 3 JSON files / 64 MiB, periodically pruned and removed at normal process exit. Turn off by removing the environment variable and restarting. Abnormal termination may leave temporary files. Do not enable for untrusted multi-user service.
- Bound visual evidence samples and SAM work; stream frame rendering; track stage seconds and reuse/skip status in downloaded report.
- Validation fixture confirms exactly one detector pass for two same-source jobs when reuse is enabled, and zero detector calls in explicit full-source fit. It is not a real-world YOLO speed benchmark.

## Local protection
- Loopback serving is required: `--host 127.0.0.1` and host allowlist only localhost / 127.0.0.1. Cross-origin mutation requests blocked. CSP, anti-framing, no-store, permissions and referrer headers on normal responses.
- One active upload or job per process; request content-length and streamed upload cap before multipart parsing; bounded disk spooling (extra disk I/O compared to previous app), 90-second total/15-second idle upload budget. Uploaded video max 80 MiB; request envelope max video limit + 1 MiB.
- CPU source limit: MP4, 60 seconds, 1800 frames, 4 MP, 60 FPS. Output cap remains 2,073,600 pixels and even dimensions. Optional SAM <=90 frames.
- Media commands have a timeout (180 seconds for standard commands); long rendering FFmpeg subprocesses have 10-minute watchdog or 30 minutes for SAM. Cooperative tracking-loop budget is 20 minutes; cannot kill Python inference hung inside a model call. A public service needs isolated worker processes with hard timeouts and a durable queue.
- A periodic sweeper checks expired jobs and opt-in caches. Normal job results expire after one hour; users should download before clearing. No user authentication, no TLS, no production rate-limiting, no production sandboxing; do **not** expose this local workbench publicly.

## Local setup and testing

Stop previous server, rename previous `reframing_web_app` for backup, extract this phase's complete same-named folder into your project root.

```powershell
uv pip install -r reframing_web_app/requirements-app.txt
python -m uvicorn reframing_web_app.app:app --host 127.0.0.1 --port 8000 --workers 1
```

Optional real local-model setup in PHASE_127.md (CLIP) and PHASE_128.md (SAM). Run validation in a separate terminal:

```powershell
uv pip install -r reframing_web_app/requirements-dev.txt
python -m reframing_web_app.run_validation --report output/benchmarks/phase130_validation.json
```

This is preparation for deployment, not a public/cloud-ready service. The inherited Dockerfile is still an unbuilt deployment recipe. Phase 131 must validate the container; Phase 132 requires target hosting, resource budget, hardened identity and access, TLS, reverse-proxy upload limits/rate controls and isolated job workers. Real YOLO/CLIP/SAM and visual validation remain necessary.

**Formal definitions:** Caching reuses previously computed results keyed by input identity and configuration. Admission control accepts bounded work to prevent resource exhaustion. Defense in depth combines independent validation, resource limits, origin/host checks and lifecycle cleanup.

**Interview Q&A:**
- Why skip detection for full-source fit? No dynamic crop or subject segmentation is requested; tracking has no role in the result.
- Why source and model hashes rather than filename? The same local filename can refer to modified content or different detector weights.
- Why cache off by default? Track geometry may still be private. Users must opt into short-lived retention.
- Why enforce upload size during streaming? A caller can omit Content-Length or use chunked transfer. Early bounded admission protects parser resources.
- Why one worker? In-memory job state and CPU model inference are intentionally single-user; production needs an external queue and worker isolation.
- Why is this not yet production-ready? Local protective controls are not authentication, network isolation, complete dependency pinning or security audit.
