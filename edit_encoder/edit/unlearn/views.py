"""Views that change unpredictable information and leave the lesion in place.

``make_views`` returns the altered copies only. The caller prepends the
original image and treats it as view 0. All artifact drawing and composition
lives in ``edit_image``; this module only holds the training config.
"""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from edit_image import ComposeConfig, Editor, stable_seed
from data_norm.image_norm import load_rgb

__all__ = ["ViewConfig", "make_views", "n_views", "preview"]


@dataclass(frozen=True)
class ViewConfig:
    """Training-view sampling parameters.

    ``n`` is how many composed views to draw per image. The original is always
    view 0, so training sees ``n + 1`` images total.
    """

    n: int = 25
    compose: ComposeConfig = ComposeConfig.TRAINING


def n_views(config: ViewConfig | None = None) -> int:
    """Original plus composed views. Training forwards this many at once."""
    return 1 + (config or ViewConfig()).n


def make_views(image: Image.Image, config: ViewConfig | None = None) -> list[Image.Image]:
    """``config.n`` composed views. The original is not included."""
    config = config or ViewConfig()
    image = load_rgb(image)
    editor = Editor("manual")
    views = []
    for i in range(config.n):
        seed = stable_seed("view", id(image), i)
        view, _ = editor.compose(image, seed=seed, config=config.compose)
        views.append(view)
    return views


def preview(image: Image.Image, config: ViewConfig | None = None, *, title: str = "", columns: int = 7):
    """Show the original and every composed view in one figure."""
    import math

    import matplotlib.pyplot as plt

    config = config or ViewConfig()
    image = load_rgb(image)
    editor = Editor("manual")
    panels = [("original", image)]
    for i in range(config.n):
        seed = stable_seed("view", id(image), i)
        view, draw = editor.compose(image, seed=seed, config=config.compose)
        label = _label(draw)
        panels.append((label, view))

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


def _label(draw: dict) -> str:
    """Short human-readable label from a draw dict."""
    parts = []
    t = draw.get("temperature")
    if t and isinstance(t, dict):
        if "delta" in t:
            parts.append(f"t{t['delta']:+.1f}")
        else:
            parts.append("t+" if t.get("mode") == "warm" else "t-")
    if draw.get("crop"):
        span = draw["crop"].get("span", "?") if isinstance(draw["crop"], dict) else "?"
        parts.append(f"c{span}")
    h = draw.get("hair")
    if h and isinstance(h, dict):
        parts.append("h+" if h.get("density") == "overlay" else "h")
    if draw.get("purple_ink"):
        parts.append("m")
    if draw.get("black_background"):
        parts.append("bg")
    if draw.get("dscope_border"):
        parts.append("db")
    if draw.get("ruler"):
        parts.append("rl")
    return " ".join(parts) or "id"
