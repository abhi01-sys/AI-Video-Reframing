"""121.3.1.3.5.1: Independent RGB frame renderer with OpenCV fast path and PIL fallback."""
from PIL import Image, ImageFilter
from .policy_geometry_validator import OUTPUT_SIZE, validate_frame, require, size_pair

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover - PIL fallback when OpenCV/NumPy are absent
    cv2 = None
    np = None


def fit_with_blur_geometry(w, h, ow, oh):
    """Precompute crop and foreground placement geometry for fit_with_blur."""
    if w * oh >= h * ow:
        bw = max(1, round(h * ow / oh))
        bx, by, bh = (w - bw) // 2, 0, h
    else:
        bh = max(1, round(w * oh / ow))
        bx, by, bw = 0, (h - bh) // 2, w
    scale = min(ow / w, oh / h)
    fw, fh = max(1, round(w * scale)), max(1, round(h * scale))
    ox, oy = (ow - fw) // 2, (oh - fh) // 2
    return dict(
        bg_crop=(bx, by, bx + bw, by + bh),
        bg_small=(max(1, ow // 8), max(1, oh // 8)),
        fg_size=(fw, fh),
        fg_offset=(ox, oy),
        scale=scale,
    )


def fit_with_blur_array(frame, geom, out_arr, ow, oh):
    """Render blurred-background fit directly into a preallocated uint8 HxWx3 buffer."""
    bx, by, br, bb = geom["bg_crop"]
    fw, fh = geom["fg_size"]
    ox, oy = geom["fg_offset"]
    bg = cv2.resize(frame[by:bb, bx:br], geom["bg_small"], interpolation=cv2.INTER_LINEAR)
    bg = cv2.GaussianBlur(bg, (0, 0), 5, borderType=cv2.BORDER_REPLICATE)
    cv2.resize(bg, (ow, oh), dst=out_arr, interpolation=cv2.INTER_LINEAR)
    fg_interp = cv2.INTER_AREA if geom["scale"] < 1 else cv2.INTER_LINEAR
    cv2.resize(frame, (fw, fh), dst=out_arr[oy : oy + fh, ox : ox + fw], interpolation=fg_interp)
    return out_arr


def fit_with_blur(image, output_size=OUTPUT_SIZE):
    """Cover the canvas with blurred imagery; contain the entire source on top."""
    w, h = image.size
    ow, oh = size_pair(output_size, "output size")
    geom = fit_with_blur_geometry(w, h, ow, oh)
    if cv2 is not None and np is not None:
        arr = np.asarray(image)
        out = np.empty((oh, ow, 3), dtype=np.uint8)
        fit_with_blur_array(arr, geom, out, ow, oh)
        return Image.fromarray(out, mode="RGB")
    bg = image.crop(geom["bg_crop"])
    bg = bg.resize(geom["bg_small"], Image.Resampling.BILINEAR)
    bg = bg.filter(ImageFilter.GaussianBlur(5)).resize((ow, oh), Image.Resampling.BILINEAR)
    fg_interp = Image.Resampling.LANCZOS if geom["scale"] < 1 else Image.Resampling.BILINEAR
    fg = image.resize(geom["fg_size"], fg_interp)
    bg.paste(fg, geom["fg_offset"])
    return bg


def render_frame(image, job, policy, source_size, output_size=OUTPUT_SIZE):
    require(
        isinstance(image, Image.Image) and image.mode == "RGB" and image.size == tuple(source_size),
        "Expected matching RGB source image",
    )
    validate_frame(job, source_size, policy, output_size)
    if job["decision"] == "abstain":
        raise ValueError("Abstained frame cannot be rendered")
    if job["decision"] == "crop_candidate":
        result = image.crop(tuple(job["viewport"])).resize(tuple(output_size), Image.Resampling.BILINEAR)
    else:
        result = fit_with_blur(image, output_size)
    require(result.mode == "RGB" and result.size == tuple(output_size), "Invalid rendered frame")
    return result
