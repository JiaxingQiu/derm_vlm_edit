"""Lesion boxes and the square crop the encoder actually sees.

A detector returns ``x, y, w, h`` on the thumbnail it was shown (long side at
most 512, the same resize used for the spurious-label VLMs). The square is
cut from the original file, then the frozen encoder resizes that crop.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

THUMB_MAX = 512


def open_thumbnail(path: str | Path, max_side: int = THUMB_MAX) -> Image.Image:
    """RGB thumbnail. The long side is at most ``max_side``."""
    with Image.open(path) as opened:
        image = opened.convert("RGB")
        image.load()
    image.thumbnail((max_side, max_side))
    return image


def clamp_box(x: int, y: int, w: int, h: int, width: int, height: int) -> tuple[int, int, int, int] | None:
    """Clip a box to the image. ``None`` when nothing usable remains."""
    x, y, w, h = int(x), int(y), int(w), int(h)
    if w <= 0 or h <= 0 or width <= 1 or height <= 1:
        return None
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(width, x + w)
    y2 = min(height, y + h)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return x1, y1, x2 - x1, y2 - y1


def square_box(x: float, y: float, w: float, h: float, width: int, height: int) -> tuple[int, int, int]:
    """Smallest square that contains the box and stays inside the image.

    The square keeps the longer side and is recentered. It shrinks only when
    the image itself is smaller than that side.
    """
    side = min(max(float(w), float(h)), float(width), float(height))
    side = max(side, 1.0)
    cx = float(x) + float(w) / 2.0
    cy = float(y) + float(h) / 2.0
    x0 = min(max(0.0, cx - side / 2.0), width - side)
    y0 = min(max(0.0, cy - side / 2.0), height - side)
    xi, yi, si = int(round(x0)), int(round(y0)), int(round(side))
    si = max(1, min(si, width, height))
    xi = min(max(0, xi), width - si)
    yi = min(max(0, yi), height - si)
    return xi, yi, si


def bbox_from_mask(mask: np.ndarray, min_pixels: int = 16) -> tuple[int, int, int, int] | None:
    """``x, y, w, h`` around the nonzero pixels. ``None`` when the mask is empty."""
    ys, xs = np.where(np.asarray(mask) > 0)
    if len(xs) < min_pixels:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return x0, y0, x1 - x0 + 1, y1 - y0 + 1


def crop_square(
    path: str | Path,
    x: float,
    y: float,
    w: float,
    h: float,
    thumb_w: int,
    thumb_h: int,
) -> Image.Image:
    """Square crop of the original file, from a box measured on the thumbnail."""
    with Image.open(path) as opened:
        image = opened.convert("RGB")
        image.load()
    orig_w, orig_h = image.size
    if thumb_w < 1 or thumb_h < 1:
        raise ValueError(f"thumbnail size must be positive, got {thumb_w}x{thumb_h}")
    sx = orig_w / float(thumb_w)
    sy = orig_h / float(thumb_h)
    x0, y0, side = square_box(x * sx, y * sy, w * sx, h * sy, orig_w, orig_h)
    return image.crop((x0, y0, x0 + side, y0 + side))


def draw_box(
    image: Image.Image,
    x: int,
    y: int,
    w: int,
    h: int,
    *,
    color: str = "black",
    width: int = 3,
) -> Image.Image:
    """Copy ``image`` and draw one rectangle. ``w`` and ``h`` are the side lengths."""
    out = image.copy()
    ImageDraw.Draw(out).rectangle([int(x), int(y), int(x) + int(w), int(y) + int(h)], outline=color, width=width)
    return out
