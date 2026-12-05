"""Views that change unpredictable information and leave the lesion in place.

``make_views`` returns the altered copies only. The caller prepends the
original image and treats it as view 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from reasonedit.encoders.images import load_rgb

__all__ = ["ViewConfig", "make_views"]


@dataclass(frozen=True)
class ViewConfig:
    """Which alterations to build, and the fixed strengths of each."""

    temperature: bool = True
    blur: bool = True
    brightness: bool = True
    crops: bool = True
    temperature_deltas: tuple = (-0.2, 0.2)
    blur_radii: tuple = (1.5, 3.0)
    brightness_factors: tuple = (0.75, 1.25)


def make_views(image: Image.Image, config: ViewConfig | None = None) -> list[Image.Image]:
    """Altered RGB copies of ``image``.

    Crops come from a 4×4 grid: every 2×2 window (9) and every 3×3 window (4),
    each resized back to the original size.
    """
    config = config or ViewConfig()
    image = load_rgb(image)
    views: list[Image.Image] = []
    if config.temperature:
        views.extend(_temperature(image, delta) for delta in config.temperature_deltas)
    if config.blur:
        views.extend(_blur(image, radius) for radius in config.blur_radii)
    if config.brightness:
        views.extend(_brightness(image, factor) for factor in config.brightness_factors)
    if config.crops:
        views.extend(_crops(image))
    return views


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
