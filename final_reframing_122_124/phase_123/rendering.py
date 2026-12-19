"""Streaming diagnostic renderer, atomic output publication and verified audio copy."""
import os
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter
from PIL import Image
from .adaptive_frame_renderer import fit_with_blur, fit_with_blur_array, fit_with_blur_geometry
from .media import run, sha256, inspect_video, verify_output
from .policy_geometry_validator import require
from .planning import validate_plan

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover - PIL fallback when OpenCV/NumPy are absent
    cv2 = None
    np = None

OUT = (1080, 1920)


def read_exact(pipe, n):
    data = bytearray()
    while len(data) < n:
        chunk = pipe.read(n - len(data))
        if not chunk:
            break
        data.extend(chunk)
    return bytes(data)


def readinto_exact(pipe, mv):
    pos = 0
    total = len(mv)
    while pos < total:
        n = pipe.readinto(mv[pos:])
        if not n:
            return pos
        pos += n
    return pos


def image_render(image, job):
    if job["layout"] == "single_subject":
        return image.crop(tuple(job["viewport"])).resize(OUT, Image.Resampling.BILINEAR)
    if job["layout"] == "fit_with_blur":
        return fit_with_blur(image, OUT)
    raise ValueError("Abstention cannot render")


def render_movie(source, cache, plan, output, source_info=None):
    source = Path(source).resolve()
    output = Path(output).resolve()
    require(output.suffix.lower() == ".mp4" and output != source and not output.exists(), "New MP4 output required")
    counts = validate_plan(cache, plan)
    require(not counts.get("abstain"), "Abstentions block full-video rendering")
    require(sha256(source) == cache["source_sha256"], "Source SHA256 mismatch")
    info = source_info if source_info is not None else inspect_video(source)
    w, h = cache["width"], cache["height"]
    require(
        (info["width"], info["height"], info["frames"], str(info["fps"])) == (w, h, cache["total_frames"], cache["fps"]),
        "Source timeline mismatch",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    use_cv2 = cv2 is not None and np is not None
    pix_fmt = "bgr24" if use_cv2 else "rgb24"
    enc_threads = str(min(8, os.cpu_count() or 2))
    with TemporaryDirectory(dir=output.parent) as name:
        tmp = Path(name)
        silent = tmp / "silent.mp4"
        final = tmp / "final.mp4"
        decode = [
            "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-noautorotate", "-i", str(source),
            "-map", "0:v:0", "-an", "-sn", "-dn", "-fps_mode", "passthrough", "-pix_fmt", pix_fmt,
            "-f", "rawvideo", "pipe:1",
        ]
        encode = [
            "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-f", "rawvideo", "-pix_fmt", pix_fmt,
            "-video_size", "1080x1920", "-framerate", cache["fps"], "-i", "pipe:0", "-an",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-threads", enc_threads, "-movflags", "+faststart", str(silent),
        ]
        frame_bytes = w * h * 3
        out_bytes = OUT[0] * OUT[1] * 3
        with (tmp / "decode.log").open("w+b") as dl, (tmp / "encode.log").open("w+b") as el:
            dec = enc = None
            try:
                dec = subprocess.Popen(decode, stdout=subprocess.PIPE, stderr=dl, bufsize=max(1024 * 1024, frame_bytes))
                enc = subprocess.Popen(encode, stdin=subprocess.PIPE, stderr=el, bufsize=max(1024 * 1024, out_bytes))
                if use_cv2:
                    ow, oh = OUT
                    geom = fit_with_blur_geometry(w, h, ow, oh)
                    in_buf = bytearray(frame_bytes)
                    in_mv = memoryview(in_buf)
                    in_arr = np.frombuffer(in_buf, dtype=np.uint8).reshape((h, w, 3))
                    out_arr = np.empty((oh, ow, 3), dtype=np.uint8)
                    out_mv = memoryview(out_arr).cast("B")
                    for job in plan["frames"]:
                        require(readinto_exact(dec.stdout, in_mv) == frame_bytes, "Unexpected end of source")
                        layout = job["layout"]
                        if layout == "single_subject":
                            x, y, r, b = job["viewport"]
                            cv2.resize(in_arr[y:b, x:r], OUT, dst=out_arr, interpolation=cv2.INTER_LINEAR)
                        elif layout == "fit_with_blur":
                            fit_with_blur_array(in_arr, geom, out_arr, ow, oh)
                        else:
                            raise ValueError("Abstention cannot render")
                        enc.stdin.write(out_mv)
                        if (job["frame_id"] + 1) % 60 == 0:
                            print(f"Rendering {output.name}: {job['frame_id'] + 1}/{cache['total_frames']}", flush=True)
                else:
                    for job in plan["frames"]:
                        raw = read_exact(dec.stdout, frame_bytes)
                        require(len(raw) == frame_bytes, "Unexpected end of source")
                        out = image_render(Image.frombytes("RGB", (w, h), raw), job)
                        enc.stdin.write(out.tobytes())
                        if (job["frame_id"] + 1) % 60 == 0:
                            print(f"Rendering {output.name}: {job['frame_id'] + 1}/{cache['total_frames']}", flush=True)
                require(not dec.stdout.read(1), "Extra decoded frames")
                enc.stdin.close()
                dec.stdout.close()
                require(dec.wait() == 0 and enc.wait() == 0, "FFmpeg decode/encode failed")
            except Exception as exc:
                for p in (dec, enc):
                    if p is not None and p.poll() is None:
                        p.kill()
                for p in (dec, enc):
                    if p is not None:
                        for stream in (p.stdin, p.stdout):
                            if stream:
                                try:
                                    stream.close()
                                except (OSError, ValueError):
                                    pass
                        p.wait()
                dl.seek(0)
                el.seek(0)
                raise RuntimeError(f"{exc}: {(dl.read() + el.read()).decode(errors='replace')[-1500:]}") from exc
        run(
            [
                "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", silent, "-i", source,
                "-map", "0:v:0", "-map", "1:a?", "-c", "copy", "-map_metadata", "-1",
                "-avoid_negative_ts", "disabled", "-movflags", "+faststart", final,
            ]
        )
        verified = verify_output(source, silent, final, info, cache["source_sha256"], OUT)
        require(not output.exists(), "Output appeared during rendering")
        if os.name == "nt":
            final.rename(output)
        else:
            os.link(final, output)
    return dict(
        diagnostic_execution_passed=True,
        render_seconds=perf_counter() - start,
        layout_counts=counts,
        output=str(output),
        media_verification=verified,
        production_execution_authorized=False,
        visual_quality_verified=False,
    )
