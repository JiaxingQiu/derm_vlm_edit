"""Tuned encoder: a frozen base plus a last-block LoRA.

Registered names are ``unpredemb-{base}-{objective}`` with base in
``dinov2``, ``panderm``, ``biomedclip``, ``monet``, ``dermfm`` and objective
in ``jepa``, ``dino``, ``byol``. ``alpha = 0`` is the original encoder.
``alpha = 1`` is the adapter.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Union

import torch
import torch.nn as nn
from PIL import Image

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from edit_vlm.reasonedit.encoders.base import ImageEncoder
from data_norm.image_norm import load_rgb
from edit_vlm.reasonedit.encoders.biomedclip import BiomedCLIPEncoder
from edit_vlm.reasonedit.encoders.dermfm import DermFMEncoder
from edit_vlm.reasonedit.encoders.dinov2 import DINOv2Encoder
from edit_vlm.reasonedit.encoders.monet import MONETEncoder
from edit_vlm.reasonedit.encoders.panderm import PanDermEncoder

from edit_encoder.edit.shared.lora import attach, load_weights, read_checkpoint, set_alpha
from edit_encoder.edit.unlearn.objectives import canonical_objective

CHECKPOINTS = Path(__file__).resolve().parent / "ckpts"
_BASES = {
    "dinov2": DINOv2Encoder,
    "panderm": PanDermEncoder,
    "biomedclip": BiomedCLIPEncoder,
    "monet": MONETEncoder,
    "dermfm": DermFMEncoder,
}


def checkpoint_file(base: str, objective: str) -> Path:
    return CHECKPOINTS / f"{base}_{canonical_objective(objective)}.pt"


class UnpredEmbEncoder(ImageEncoder):
    """Base encoder with a trained LoRA. Weights load on the first ``encode``."""

    def __init__(
        self,
        base: str = "dinov2",
        objective: str = "byol",
        checkpoint: str | None = None,
        alpha: float = 1.0,
        device: Union[str, torch.device] = "cpu",
        pool: str = "cls",
    ):
        key = base.lower().strip()
        if key not in _BASES:
            raise ValueError(f"Unknown base encoder {base!r}. Expected one of {sorted(_BASES)}")
        self._base_name = key
        self._objective = canonical_objective(objective)
        self._checkpoint = Path(checkpoint) if checkpoint else checkpoint_file(key, self._objective)
        self._alpha = float(alpha)
        self._device = torch.device(device) if isinstance(device, str) else device
        self._pool = pool
        self._base: ImageEncoder | None = None
        self._adapters: dict | None = None

    def _load(self) -> None:
        if self._base is not None:
            return
        path = self._checkpoint
        if not path.is_file():
            raise FileNotFoundError(
                f"No UnpredEmb checkpoint at {path}. "
                f"python -m edit_encoder.edit.unlearn.train --encoder {self._base_name} --objective {self._objective}"
            )
        blob = read_checkpoint(path)
        if blob.get("base") != self._base_name or blob.get("objective") != self._objective:
            raise ValueError(
                f"{path} is {blob.get('base')} / {blob.get('objective')}, "
                f"not {self._base_name} / {self._objective}"
            )
        encoder = _BASES[self._base_name](device=self._device, pool=self._pool)
        encoder._load()
        _freeze(encoder._model)
        adapters = attach(vision_module(encoder), int(blob["rank"]))
        load_weights(adapters, blob)
        set_alpha(adapters, self._alpha)
        self._base = encoder
        self._adapters = adapters

    def set_alpha(self, alpha: float) -> None:
        """``0`` reproduces the base encoder. ``1`` applies the trained adapter."""
        self._alpha = float(alpha)
        if self._adapters is not None:
            set_alpha(self._adapters, self._alpha)

    @torch.no_grad()
    def encode(self, images: Union[List[Image.Image], Image.Image]) -> torch.Tensor:
        self._load()
        return self._base.encode(images)

    @property
    def dim(self) -> int:
        self._load()
        return self._base.dim

    @property
    def name(self) -> str:
        return f"unpredemb-{self._base_name}-{self._objective}"


def vision_module(encoder: ImageEncoder) -> nn.Module:
    """Vision trunk. CLIP models also carry a text tower, which stays untouched."""
    model = encoder._model
    for name in ("visual", "vision_model"):
        visual = getattr(model, name, None)
        if isinstance(visual, nn.Module):
            return visual
    return model


def embed(encoder: ImageEncoder, images: list[Image.Image], *, chunk: int = 8) -> torch.Tensor:
    """Same preprocessing as ``encode``, with gradients left on.

    Used by training. Inference goes through ``UnpredEmbEncoder.encode``.
    """
    encoder._load()
    images = [load_rgb(image) for image in images]
    if not images:
        raise ValueError("no images to embed")
    step = max(int(chunk), 1)
    rows = [_embed_chunk(encoder, images[start:start + step]) for start in range(0, len(images), step)]
    return torch.cat(rows, dim=0)


def _embed_chunk(encoder: ImageEncoder, images: list[Image.Image]) -> torch.Tensor:
    if isinstance(encoder, DINOv2Encoder):
        inputs = encoder._processor(images=images, return_tensors="pt").to(encoder._device)
        outputs = encoder._model(**inputs)
        if encoder._pool == "cls":
            emb = outputs.last_hidden_state[:, 0, :]
        else:
            emb = outputs.last_hidden_state[:, 1:, :].mean(dim=1)
        return emb.float()
    if isinstance(encoder, PanDermEncoder):
        tokens = encoder._model.forward_features(encoder._preprocess(images))
        if encoder._pool == "cls":
            emb = tokens[:, 0, :]
        else:
            emb = tokens[:, 1:, :].mean(dim=1)
        return emb.float()
    if isinstance(encoder, BiomedCLIPEncoder):
        pixels = torch.stack([encoder._preprocess(image) for image in images]).to(encoder._device)
        return encoder._model.encode_image(pixels).float()
    if isinstance(encoder, (MONETEncoder, DermFMEncoder)):
        return encoder._embed(images)
    raise TypeError(f"No training forward for {type(encoder).__name__}")


def _freeze(module) -> None:
    module.eval()
    for param in module.parameters():
        param.requires_grad_(False)
