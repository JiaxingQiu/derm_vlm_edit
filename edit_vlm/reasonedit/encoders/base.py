"""Abstract base class for standalone image encoders.

Any image encoder that can be used as the vision half of a dual embedding
must subclass ImageEncoder and implement encode(), dim, and name.

Callers that embed or display an image should open it with ``load_rgb``.
``_ensure_list`` applies the same short-edge resize again, so a caller that
skips ``load_rgb`` still does not feed a multi-megapixel image into the model.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Union

import torch
from PIL import Image

from .images import downsize_pil


class ImageEncoder(ABC):
    """Abstract wrapper for any image embedding model.

    Subclasses must implement:
        encode(images) -> [B, dim] float32 tensor
        dim            -> int (embedding dimensionality)
        name           -> str (short identifier for logging/saving)
    """

    @abstractmethod
    def encode(self, images: Union[List[Image.Image], Image.Image]) -> torch.Tensor:
        """Encode one or more PIL images into a dense embedding.

        Args:
            images: Single PIL Image or list of PIL Images.

        Returns:
            torch.Tensor of shape [B, dim], dtype float32, on self.device.
        """

    @property
    @abstractmethod
    def dim(self) -> int:
        """Embedding dimensionality (e.g. 1024 for DINOv2-large)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short name used in logs and saved checkpoints."""

    # ------------------------------------------------------------------
    # Convenience helpers shared by all subclasses
    # ------------------------------------------------------------------

    def _ensure_list(self, images: Union[List[Image.Image], Image.Image]) -> List[Image.Image]:
        """Normalise input to a list and downsize to ``ENCODE_SHORT_EDGE``.

        Every encoder resizes to 224 anyway, so shrinking large images here
        avoids expensive PIL → tensor work on multi-megapixel inputs (e.g.
        MIDAS at 4032 × 3024).
        """
        if isinstance(images, Image.Image):
            images = [images]
        else:
            images = list(images)
        return [downsize_pil(img) for img in images]
