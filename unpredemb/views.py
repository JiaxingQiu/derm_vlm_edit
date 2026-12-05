"""Views that change unpredictable information and leave the lesion in place.

``make_views`` returns the altered copies only. The caller prepends the
original image and treats it as view 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from reasonedit.encoders.images import load_rgb

__all__ = ["ViewConfig", "make_views", "n_views", "preview"]


@dataclass(frozen=True)
class ViewConfig:
    """Which alterations to build, and how many copies of each.

    An empty tuple, or a count of 0, keeps the transform in the code and
    adds no views.
    """

    temperature: bool = True
    blur: bool = True
    brightness: bool = True
    crops: bool = True
    temperature_deltas: tuple = (-0.70, -0.50, -0.30, -0.10, 0.10, 0.30, 0.50, 0.70)
    blur_radii: tuple = ()
    brightness_factors: tuple = ()
    n_hair: int = 4
    n_markers: int = 2


def n_views(config: ViewConfig | None = None) -> int:
    """Original plus every altered copy. Training forwards this many at once."""
    config = config or ViewConfig()
    count = 1
    if config.temperature:
        count += len(config.temperature_deltas)
    if config.blur:
        count += len(config.blur_radii)
    if config.brightness:
        count += len(config.brightness_factors)
    if config.crops:
        count += _n_crops()
    return count + config.n_hair + config.n_markers


def make_views(image: Image.Image, config: ViewConfig | None = None) -> list[Image.Image]:
    """Altered RGB copies of ``image``. The original is not included."""
    return [view for _, view in _panels(image, config)[1:]]


def preview(image: Image.Image, config: ViewConfig | None = None, *, title: str = "", columns: int = 7):
    """Show the original and every view in one figure.

    A new view added in ``_panels`` shows up here with no extra plotting code.
    """
    import math

    import matplotlib.pyplot as plt

    panels = _panels(image, config)
    cols = max(int(columns), 1)
    rows = math.ceil(len(panels) / cols)
    figure, axes = plt.subplots(rows, cols, figsize=(cols * 2.1, rows * 2.1), squeeze=False)
    flat = axes.ravel()
    for ax, (label, view) in zip(flat, panels):
        ax.imshow(view)
        ax.set_title(label, fontsize=8)
        ax.axis("off")
    for ax in flat[len(panels):]:
        ax.axis("off")
    if title:
        figure.suptitle(title, fontsize=11)
    figure.tight_layout()
    plt.show()
    return figure


def _panels(image: Image.Image, config: ViewConfig | None) -> list[tuple[str, Image.Image]]:
    """Original first, then each altered copy with the label ``preview`` prints."""
    config = config or ViewConfig()
    image = load_rgb(image)
    panels = [("original", image)]
    if config.temperature:
        panels.extend(
            (f"temp {delta:+.2f}", _temperature(image, delta))
            for delta in config.temperature_deltas
        )
    if config.blur:
        panels.extend((f"blur {radius:g}", _blur(image, radius)) for radius in config.blur_radii)
    if config.brightness:
        panels.extend(
            (f"bright {factor:g}", _brightness(image, factor))
            for factor in config.brightness_factors
        )
    if config.crops:
        panels.extend((f"crop {i}", crop) for i, crop in enumerate(_crops(image), start=1))
    few = max(config.n_hair // 2, 0)
    panels.extend(
        (f"hair {'few' if i < few else 'many'} {i % max(few, 1) + 1}", _hair(image, i))
        for i in range(config.n_hair)
    )
    panels.extend((f"marker {i}", _markers(image, i - 1)) for i in range(1, config.n_markers + 1))
    return panels


def _temperature(image: Image.Image, delta: float) -> Image.Image:
    """``delta > 0`` warms the image (more red, less blue)."""
    pixels = np.asarray(image, dtype=np.float32).copy()
    pixels[..., 0] *= 1.0 + delta
    pixels[..., 2] *= 1.0 - delta
    np.clip(pixels, 0, 255, out=pixels)
    return Image.fromarray(pixels.astype(np.uint8), mode="RGB")


def _blur(image: Image.Image, radius: float) -> Image.Image:
    return image.filter(ImageFilter.GaussianBlur(radius=radius))


def _brightness(image: Image.Image, factor: float) -> Image.Image:
    return ImageEnhance.Brightness(image).enhance(factor)


def _n_crops() -> int:
    """2×2 windows (9) plus 3×3 windows (4) on a 4×4 grid."""
    return sum((5 - span) ** 2 for span in (2, 3))


def _crops(image: Image.Image) -> list[Image.Image]:
    width, height = image.size
    if width < 4 or height < 4:
        return []
    crops = []
    for span in (2, 3):
        for row in range(5 - span):
            for col in range(5 - span):
                box = (
                    round(col * width / 4),
                    round(row * height / 4),
                    round((col + span) * width / 4),
                    round((row + span) * height / 4),
                )
                crops.append(image.crop(box).resize((width, height), Image.BICUBIC))
    return crops


def _hair(image: Image.Image, variant: int) -> Image.Image:
    """Thin dark strands. The first half of the copies are light; the rest are dense."""
    width, height = image.size
    rng = np.random.default_rng(_seed(image, variant, 1))
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    if variant < 2:
        for _ in range(12):
            _strand(draw, rng, width, height, long=True)
    else:
        angle = (0.35 if variant == 2 else 1.15) + rng.uniform(-0.12, 0.12)
        _even(draw, rng, width, height, count=22, angle=angle)
    return _composite(image, overlay)


def _markers(image: Image.Image, variant: int) -> Image.Image:
    """Six purple ink scribbles on a ring around the center of the field."""
    width, height = image.size
    rng = np.random.default_rng(_seed(image, variant, 2))
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    radius = (0.28 if variant % 2 == 0 else 0.36) * min(width, height)
    phase = variant * np.pi / 6
    center_x, center_y = width / 2, height / 2
    for step in range(6):
        angle = phase + step * (2 * np.pi / 6)
        _scribble(
            draw,
            rng,
            center_x + radius * np.cos(angle),
            center_y + radius * np.sin(angle),
        )
    return _composite(image, overlay)


def _strand(draw: ImageDraw.ImageDraw, rng: np.random.Generator, width: int, height: int, *, long: bool) -> None:
    span = max(width, height)
    length = rng.uniform(0.45, 0.95) * span if long else rng.uniform(0.18, 0.4) * span
    start = (rng.uniform(0, width), rng.uniform(0, height))
    angle = rng.uniform(0, 2 * np.pi)
    end = (start[0] + length * np.cos(angle), start[1] + length * np.sin(angle))
    bend = rng.uniform(-0.12, 0.12) * length
    mid = (
        (start[0] + end[0]) / 2 + bend * np.sin(angle),
        (start[1] + end[1]) / 2 - bend * np.cos(angle),
    )
    color = (
        int(rng.integers(18, 48)),
        int(rng.integers(12, 32)),
        int(rng.integers(8, 22)),
        int(rng.integers(170, 230)),
    )
    draw.line(_bezier(start, mid, end), fill=color, width=1)


def _even(draw: ImageDraw.ImageDraw, rng: np.random.Generator, width: int, height: int, count: int, angle: float) -> None:
    """Parallel strands spaced evenly across the frame."""
    normal_x, normal_y = -np.sin(angle), np.cos(angle)
    corners = ((0, 0), (width, 0), (0, height), (width, height))
    projections = [x * normal_x + y * normal_y for x, y in corners]
    low, high = min(projections), max(projections)
    span = max(width, height) * 1.4
    gap = (high - low) / count
    center_x, center_y = width / 2, height / 2
    center = center_x * normal_x + center_y * normal_y
    for step in range(count):
        offset = low + (step + 0.5) * gap + rng.uniform(-0.15, 0.15) * gap
        shift = offset - center
        point_x = center_x + shift * normal_x
        point_y = center_y + shift * normal_y
        this = angle + rng.uniform(-0.05, 0.05)
        half = span / 2
        start = (point_x - half * np.cos(this), point_y - half * np.sin(this))
        end = (point_x + half * np.cos(this), point_y + half * np.sin(this))
        bend = rng.uniform(-0.03, 0.03) * span
        mid = (
            (start[0] + end[0]) / 2 + bend * np.sin(this),
            (start[1] + end[1]) / 2 - bend * np.cos(this),
        )
        color = (
            int(rng.integers(20, 50)),
            int(rng.integers(14, 34)),
            int(rng.integers(10, 24)),
            int(rng.integers(160, 220)),
        )
        draw.line(_bezier(start, mid, end), fill=color, width=1)


def _scribble(draw: ImageDraw.ImageDraw, rng: np.random.Generator, x: float, y: float) -> None:
    """A small cross-hatched ink cluster, like a surgical-marker scribble."""
    ink = (
        int(rng.integers(80, 120)),
        int(rng.integers(25, 50)),
        int(rng.integers(130, 175)),
        int(rng.integers(180, 230)),
    )
    for _ in range(10):
        arm = float(rng.uniform(6, 14))
        angle = rng.uniform(0, np.pi)
        jx, jy = rng.uniform(-3, 3), rng.uniform(-3, 3)
        dx, dy = arm * np.cos(angle), arm * np.sin(angle)
        draw.line(
            [(x + jx - dx, y + jy - dy), (x + jx + dx, y + jy + dy)],
            fill=ink,
            width=1,
        )


def _bezier(start, mid, end, steps: int = 24) -> list[tuple[float, float]]:
    points = []
    for t in np.linspace(0, 1, steps):
        x = (1 - t) ** 2 * start[0] + 2 * (1 - t) * t * mid[0] + t ** 2 * end[0]
        y = (1 - t) ** 2 * start[1] + 2 * (1 - t) * t * mid[1] + t ** 2 * end[1]
        points.append((float(x), float(y)))
    return points


def _composite(image: Image.Image, overlay: Image.Image) -> Image.Image:
    base = image.convert("RGBA")
    return Image.alpha_composite(base, overlay).convert("RGB")


def _seed(image: Image.Image, variant: int, kind: int) -> int:
    small = np.asarray(image.resize((8, 8)), dtype=np.uint64)
    return int((small.sum() + variant * 10007 + kind * 100003) % (2**32))
