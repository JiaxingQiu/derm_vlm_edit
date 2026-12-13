"""Views that change unpredictable information and leave the lesion in place.

``make_views`` returns the altered copies only. The caller prepends the
original image and treats it as view 0. Artifact drawing lives in
``edit_image``; this module only chooses which artifacts to stack.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from edit_image import Editor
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
    editor = Editor("manual")
    panels = [("original", image)]
    windows = _crops(image) if config.crop else []
    for i in range(config.n):
        rng = np.random.default_rng(_seed(image, i, 0))
        parts: list[str] = []

        delta = float(rng.choice(config.temperature_deltas))
        parts.append(f"t{delta:+.1f}")

        if windows and rng.random() < config.crop_prob:
            idx = int(rng.integers(0, len(windows)))
            view = editor.apply(windows[idx], "temperature", delta=delta)
            parts.append(f"c{idx + 1}")
        else:
            view = editor.apply(image, "temperature", delta=delta)

        if rng.random() < config.hair_prob:
            variant = int(rng.integers(0, 4))
            density = "overlay" if variant >= 2 else "peripheral"
            view = editor.apply(view, "hair", density=density, seed=variant)
            parts.append("h" + ("+" if variant >= 2 else ""))

        if rng.random() < config.marker_prob:
            variant = int(rng.integers(0, 2))
            view = editor.apply(view, "purple_ink", seed=variant)
            parts.append("m")

        panels.append((" ".join(parts), view))
    return panels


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


def _seed(image: Image.Image, variant: int, kind: int) -> int:
    small = np.asarray(image.resize((8, 8)), dtype=np.uint64)
    return int((small.sum() + variant * 10007 + kind * 100003) % (2**32))
