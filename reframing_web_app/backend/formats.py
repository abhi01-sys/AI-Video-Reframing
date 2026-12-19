"""Validated output dimensions and exact, aspect-ratio-preserving crop geometry."""
from math import gcd
from .policy_geometry_validator import require, size_pair

DEFAULT_OUTPUT_SIZE = (1080, 1920)
PRESETS = {
    "9:16": DEFAULT_OUTPUT_SIZE,
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350),
}
MIN_SIDE = 64
MAX_SIDE = 1920
MAX_PIXELS = 1920 * 1080

def validate_output_size(value):
    w, h = size_pair(value, "output size")
    require(MIN_SIDE <= w <= MAX_SIDE and MIN_SIDE <= h <= MAX_SIDE,
            "Output dimensions must be between 64 and 1920 pixels")
    require(w % 2 == 0 and h % 2 == 0, "Output dimensions must be even for H.264/yuv420p")
    require(w * h <= MAX_PIXELS, "Output exceeds 2,073,600-pixel CPU limit")
    return w, h

def ratio(value):
    w, h = validate_output_size(value)
    divisor = gcd(w, h)
    return w // divisor, h // divisor

def crop_size(source_width, source_height, output_size=DEFAULT_OUTPUT_SIZE):
    """Largest integer source crop having exactly the requested output aspect ratio.

    Return None if even the reduced ratio cannot fit. A caller must abstain or
    use explicitly authorized full-source fit, never stretch the crop.
    """
    w, h = size_pair((source_width, source_height), "source size")
    a, b = ratio(output_size)
    k = min(w // a, h // b)
    return (a * k, b * k) if k else None
