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
    """Composed view sampling. Each view is built by a sequence of independent
    random choices: temperature → crop → hair → markers.

    ``n`` is how many composed views to draw per image. The original is always
    view 0, so training sees ``n + 1`` images total. Cropping is hierarchical:
    the full frame is kept with probability ``1 - crop_prob``, and otherwise
    one window is drawn uniformly.
    """

    n: int = 25
    temperature_deltas: tuple = (-0.50, -0.30, -0.10, 0.10, 0.30, 0.50)
    crop: bool = True
    crop_prob: float = 0.7
    hair_prob: float = 0.4
    marker_prob: float = 0.3


def n_views(config: ViewConfig | None = None) -> int:
    """Original plus composed views. Training forwards this many at once."""
    return 1 + (config or ViewConfig()).n


def make_views(image: Image.Image, config: ViewConfig | None = None) -> list[Image.Image]:
    """``config.n`` composed views. The original is not included."""
    return [view for _, view in _panels(image, config)[1:]]


def preview(image: Image.Image, config: ViewConfig | None = None, *, title: str = "", columns: int = 7):
    """Show the original and every composed view in one figure."""
    import math

    import matplotlib.pyplot as plt

    panels = _panels(image, config)
    cols = max(int(columns), 1)
    rows = math.ceil(len(panels) / cols)
    figure, axes = plt.subplots(rows, cols, figsize=(cols * 2.1, rows * 2.1), squeeze=False)
    flat = axes.ravel()
    for ax, (label, view) in zip(flat, panels):
        ax.imshow(view)
        ax.set_title(label, fontsize=7)
        ax.axis("off")
    for ax in flat[len(panels):]:
        ax.axis("off")
    if title:
        figure.suptitle(title, fontsize=11)
    figure.tight_layout()
    plt.show()
    return figure


def _panels(image: Image.Image, config: ViewConfig | None) -> list[tuple[str, Image.Image]]:
    """Original first, then each composed view with a short label."""
    config = config or ViewConfig()
    image = load_rgb(image)
    panels = [("original", image)]
    windows = _crops(image) if config.crop else []
    for i in range(config.n):
        rng = np.random.default_rng(_seed(image, i, 0))
        parts: list[str] = []

        delta = float(rng.choice(config.temperature_deltas))
        parts.append(f"t{delta:+.1f}")

        if windows and rng.random() < config.crop_prob:
            idx = int(rng.integers(0, len(windows)))
            view = _temperature(windows[idx], delta)
            parts.append(f"c{idx + 1}")
        else:
            view = _temperature(image, delta)

        if rng.random() < config.hair_prob:
            variant = int(rng.integers(0, 4))
            view = _hair(view, variant)
            parts.append("h" + ("+" if variant >= 2 else ""))

        if rng.random() < config.marker_prob:
            variant = int(rng.integers(0, 2))
            view = _markers(view, variant)
            parts.append("m")

        panels.append((" ".join(parts), view))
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
    """Thin dark strands around one main direction.

    Strands stay close to that direction, with a slight bend. A few run
    another way. Dense copies draw many more strands, not a wider fan.
    """
    width, height = image.size
    rng = np.random.default_rng(_seed(image, variant, 1))
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    main = float(rng.uniform(0, np.pi))
    count = 12 if variant < 2 else 70
    for _ in range(count):
        if rng.random() < 0.06:
            angle = main + float(rng.uniform(-1.1, 1.1))
        else:
            angle = main + float(rng.normal(0, 0.16))
        _strand(draw, rng, width, height, angle)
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


def _strand(draw: ImageDraw.ImageDraw, rng: np.random.Generator, width: int, height: int, angle: float) -> None:
    span = max(width, height)
    length = rng.uniform(0.4, 1.05) * span
    start = (rng.uniform(-0.1, 1.1) * width, rng.uniform(-0.1, 1.1) * height)
    end = (start[0] + length * np.cos(angle), start[1] + length * np.sin(angle))
    bend = rng.uniform(-0.06, 0.06) * length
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
