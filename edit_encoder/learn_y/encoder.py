"""Frozen base encoder plus a diagnosis-supervised LoRA.

The registered name is ``learny-{base}-infonce``. ``alpha = 0`` is the
original encoder. ``alpha = 1`` is the tuned one.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Union

import torch
import torch.nn as nn
from PIL import Image

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from reasonedit.encoders.base import ImageEncoder
from reasonedit.encoders.biomedclip import BiomedCLIPEncoder
from reasonedit.encoders.dinov2 import DINOv2Encoder
from reasonedit.encoders.panderm import PanDermEncoder

from edit_encoder.shared.cache import run_dir
from edit_encoder.shared.lora import attach, load_weights, read_checkpoint, set_alpha
from edit_encoder.unlearn.encoder import embed, vision_module

_BASES = {
    "dinov2": DINOv2Encoder,
    "panderm": PanDermEncoder,
    "biomedclip": BiomedCLIPEncoder,
}


def encoder_name(base: str) -> str:
    return f"learny-{base.lower().strip()}-infonce"


def checkpoint_file(base: str) -> Path:
    return run_dir("learn_y", encoder_name(base)) / "adapter.pt"


class LearnYEncoder(ImageEncoder):
    """Base encoder with a trained diagnosis LoRA. Weights load on the first encode."""

    def __init__(
        self,
        base: str = "panderm",
        objective: str = "infonce",
        checkpoint: str | None = None,
        alpha: float = 1.0,
        device: Union[str, torch.device] = "cpu",
        pool: str = "cls",
    ):
        key = base.lower().strip()
        if key not in _BASES:
            raise ValueError(f"Unknown base encoder {base!r}. Expected one of {sorted(_BASES)}")
        if objective.lower().strip() not in {"infonce", "clip"}:
            raise ValueError(f"learn_y only trains infonce, got {objective!r}")
        self._base_name = key
        self._objective = "infonce"
        self._checkpoint = Path(checkpoint) if checkpoint else checkpoint_file(key)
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
                f"No learn_y checkpoint at {path}. "
                f"python -m edit_encoder.learn_y.train --encoder {self._base_name}"
            )
        blob = read_checkpoint(path)
        if blob.get("base") != self._base_name:
            raise ValueError(f"{path} is {blob.get('base')}, not {self._base_name}")
        encoder = _BASES[self._base_name](device=self._device, pool=self._pool)
        encoder._load()
        _freeze(encoder._model)
        adapters = attach(vision_module(encoder), int(blob["rank"]))
        load_weights(adapters, blob)
        set_alpha(adapters, self._alpha)
        self._base = encoder
        self._adapters = adapters

    def set_alpha(self, alpha: float) -> None:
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
        return encoder_name(self._base_name)


def _freeze(module: nn.Module) -> None:
    module.eval()
    for param in module.parameters():
        param.requires_grad_(False)


__all__ = ["LearnYEncoder", "checkpoint_file", "embed", "encoder_name", "vision_module"]
