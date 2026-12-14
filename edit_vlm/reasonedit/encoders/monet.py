"""MONET image encoder.

CLIP ViT-L/14 trained on 105,550 dermatology images paired with captions from
the medical literature (Nature Medicine 2024). The embedding is the projected
image feature, 768-d. ``pool="cls"`` is that published vector. ``pool="mean"``
applies the same projection to the mean of the patch tokens.

HuggingFace id:
    suinleelab/monet
"""

from __future__ import annotations

from typing import List, Union

import torch
from PIL import Image

from .base import ImageEncoder


class MONETEncoder(ImageEncoder):
    """Frozen MONET vision tower, loaded with ``transformers``."""

    def __init__(
        self,
        model_name: str = "suinleelab/monet",
        device: Union[str, torch.device] = "cpu",
        pool: str = "cls",
    ):
        if pool not in ("cls", "mean"):
            raise ValueError(f"pool must be cls or mean, got {pool!r}")
        self._model_name = model_name
        self._device = torch.device(device) if isinstance(device, str) else device
        self._pool = pool
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is not None:
            return
        from transformers import CLIPImageProcessor, CLIPModel

        print(f"[MONETEncoder] Loading {self._model_name} ...")
        self._processor = CLIPImageProcessor.from_pretrained(self._model_name)
        model = CLIPModel.from_pretrained(self._model_name)
        model.eval()
        self._model = model.to(self._device)
        self._dim = int(model.projection_dim)
        print(f"[MONETEncoder] Loaded ({self._dim}-d, pool={self._pool})")

    def _pixels(self, images: List[Image.Image]) -> torch.Tensor:
        images = [image.convert("RGB") if image.mode != "RGB" else image for image in images]
        batch = self._processor(images=images, return_tensors="pt")
        return batch["pixel_values"].to(self._device)

    def _embed(self, images: Union[List[Image.Image], Image.Image]) -> torch.Tensor:
        self._load()
        pixels = self._pixels(self._ensure_list(images))
        vision = self._model.vision_model(pixel_values=pixels)
        if self._pool == "cls":
            pooled = vision.pooler_output
        else:
            tokens = vision.last_hidden_state[:, 1:, :].mean(dim=1)
            pooled = self._model.vision_model.post_layernorm(tokens)
        return self._model.visual_projection(pooled).float()

    @torch.no_grad()
    def encode(self, images: Union[List[Image.Image], Image.Image]) -> torch.Tensor:
        return self._embed(images)

    @property
    def dim(self) -> int:
        self._load()
        return self._dim

    @property
    def name(self) -> str:
        return f"monet_{self._pool}"
