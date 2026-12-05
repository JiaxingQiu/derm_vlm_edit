"""Shared image prepare step. Call it every time an image is embedded or shown.

This does not write a resized copy of the dataset. ``load_rgb`` opens the
original file, returns RGB with short edge 256, and the caller discards it.
PanDerm and DINOv2 then crop that result to 224.
"""

from __future__ import annotations

from PIL import Image

ENCODE_SHORT_EDGE = 256


def downsize_pil(image: Image.Image, short_edge: int = ENCODE_SHORT_EDGE) -> Image.Image:
    """Resize so the short edge equals ``short_edge``. Already-small images stay as they are."""
    width, height = image.size
    short = min(width, height)
    if short <= short_edge:
        return image
    scale = short_edge / short
    return image.resize((round(width * scale), round(height * scale)), Image.BICUBIC)


def load_rgb(source) -> Image.Image:
    """RGB image with short edge ``ENCODE_SHORT_EDGE``.

    ``source`` is a path or a PIL image. Embedding and the viz both call this,
    so a thumbnail is the same picture the encoder received.
    """
    if isinstance(source, Image.Image):
        image = source if source.mode == "RGB" else source.convert("RGB")
    else:
        with Image.open(source) as opened:
            image = opened.convert("RGB")
    return downsize_pil(image)
