"""Universal image preprocessing before any encoder, VLM, or downstream model.

This is the image counterpart of ``eng.text_norm`` (text normalization).
Every pipeline that touches an image should load and resize through here
so that one improvement applies everywhere.

For counterfactual image generation (spurious artifacts, Editor, compose),
see ``edit_image/``.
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


def load_rgb(source, short_edge: int = ENCODE_SHORT_EDGE) -> Image.Image:
    """RGB image with short edge resized to ``short_edge``.

    ``source`` is a file path or a PIL image. Embedding, viz, training, and
    eval all call this so the same picture reaches every model.
    """
    if isinstance(source, Image.Image):
        image = source if source.mode == "RGB" else source.convert("RGB")
    else:
        with Image.open(source) as opened:
            image = opened.convert("RGB")
    return downsize_pil(image, short_edge)
