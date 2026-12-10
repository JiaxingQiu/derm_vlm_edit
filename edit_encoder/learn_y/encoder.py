"""Frozen base encoder plus a diagnosis-supervised edit.

Modes:

* ``learny-{base}-linear``     — learned linear map W on frozen embeddings.
* ``learny-{base}-last_block`` — every weight in the last transformer block.
* ``learny-{base}-lora8``      — rank-8 LoRA on the last block attention.
* ``learny-{base}-lora16``     — rank-16, etc.

``alpha = 0`` is the original encoder.  ``alpha = 1`` is the tuned one.
"""

from __future__ import annotations

import re
import sys
from functools import partial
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
from reasonedit.encoders.dermfm import DermFMEncoder
from reasonedit.encoders.dinov2 import DINOv2Encoder
from reasonedit.encoders.monet import MONETEncoder
from reasonedit.encoders.panderm import PanDermEncoder

from edit_encoder.shared.cache import run_dir
from edit_encoder.shared.lora import _last_blocks, attach, load_weights, read_checkpoint, set_alpha
from edit_encoder.unlearn.encoder import embed, vision_module

_BASES = {
    "dinov2": DINOv2Encoder,
    "panderm": PanDermEncoder,
    "biomedclip": BiomedCLIPEncoder,
    "monet": MONETEncoder,
    "dermfm": DermFMEncoder,
    "dermfm-aligned": partial(DermFMEncoder, features="aligned"),
}

_FIXED_METHODS = ("linear", "last_block")


def _is_valid_method(method: str) -> bool:
    return method in _FIXED_METHODS or bool(re.fullmatch(r"lora\d+", method))


def encoder_name(
    base: str,
    method: str = "lora8",
    top_k: int | None = None,
    loss: str | None = None,
    aug: str | None = None,
    label_col: str | None = None,
) -> str:
    name = f"learny-{base.lower().strip()}-{method}"
    if loss is not None:
        name += f"-{loss.lower().strip()}"
    if top_k is not None:
        name += f"-top{int(top_k)}dx"
    if aug:
        name += f"-aug_{str(aug).lower().strip()}"
    if label_col is not None:
        from edit_encoder.learn_y.data import label_column

        grain = label_column(label_col)
        if grain != "y16":
            name += "-ymid" if grain == "y_mid" else f"-{grain}"
    return name


def checkpoint_file(
    base: str,
    method: str = "lora8",
    top_k: int | None = None,
    loss: str | None = None,
    aug: str | None = None,
    label_col: str | None = None,
) -> Path:
    return run_dir("learn_y", encoder_name(base, method, top_k, loss, aug, label_col)) / "adapter.pt"


class LearnYEncoder(ImageEncoder):
    """Base encoder with a trained diagnosis edit.  Weights load on first encode."""

    def __init__(
        self,
        base: str = "panderm",
        objective: str = "lora8",
        checkpoint: str | None = None,
        alpha: float = 1.0,
        device: Union[str, torch.device] = "cpu",
        pool: str = "cls",
        top_k: int | None = None,
        loss: str | None = None,
        aug: str | None = None,
        label_col: str | None = None,
    ):
        key = base.lower().strip()
        if key not in _BASES:
            raise ValueError(f"Unknown base encoder {base!r}. Expected one of {sorted(_BASES)}")
        method = objective.lower().strip()
        if not _is_valid_method(method):
            raise ValueError(f"learn_y method {objective!r} not recognised. Try: linear, last_block, lora8, lora16, ...")
        self._base_name = key
        self._method = method
        self._top_k = None if top_k is None else int(top_k)
        self._loss = loss.lower().strip() if loss else None
        self._aug = str(aug).lower().strip() if aug else None
        self._label_col = label_col
        self._checkpoint = Path(checkpoint) if checkpoint else checkpoint_file(
            key, method, self._top_k, self._loss, self._aug, label_col,
        )
        self._alpha = float(alpha)
        self._device = torch.device(device) if isinstance(device, str) else device
        self._pool = pool
        self._base: ImageEncoder | None = None
        self._adapters: dict | None = None
        self._linear_W: torch.Tensor | None = None

    def _load(self) -> None:
        if self._base is not None:
            return
        path = self._checkpoint
        if not path.is_file():
            raise FileNotFoundError(
                f"No learn_y checkpoint at {path}. "
                f"python -m edit_encoder.learn_y.run --encoder {self._base_name} --method {self._method}"
            )
        blob = read_checkpoint(path)
        if blob.get("base") != self._base_name:
            raise ValueError(f"{path} is {blob.get('base')}, not {self._base_name}")

        encoder = _BASES[self._base_name](device=self._device, pool=self._pool)
        encoder._load()
        _freeze(encoder._model)

        if blob.get("type") == "linear_map":
            self._linear_W = blob["W"].to(self._device)
        elif blob.get("type") == "last_block":
            _load_block(vision_module(encoder), blob["block"], self._alpha)
        else:
            adapters = attach(vision_module(encoder), int(blob["rank"]))
            load_weights(adapters, blob)
            set_alpha(adapters, self._alpha)
            self._adapters = adapters

        self._base = encoder

    def set_alpha(self, alpha: float) -> None:
        self._alpha = float(alpha)
        if self._adapters is not None:
            set_alpha(self._adapters, self._alpha)

    @torch.no_grad()
    def encode(self, images: Union[List[Image.Image], Image.Image]) -> torch.Tensor:
        self._load()
        z = self._base.encode(images)
        if self._linear_W is not None:
            a = self._alpha
            if a == 0:
                return z
            z_edit = z.float() @ self._linear_W.T.to(z.device)
            if a == 1:
                return z_edit.to(z.dtype)
            return (((1 - a) * z.float()) + (a * z_edit)).to(z.dtype)
        return z

    @property
    def dim(self) -> int:
        self._load()
        return self._base.dim

    @property
    def name(self) -> str:
        return encoder_name(
            self._base_name, self._method, self._top_k, self._loss, self._aug, self._label_col,
        )


def _load_block(module: nn.Module, tuned: dict, alpha: float) -> None:
    _, blocks = _last_blocks(module)
    block = blocks[-1]
    if alpha == 0:
        return
    device = next(block.parameters()).device
    if alpha == 1:
        block.load_state_dict({key: value.to(device) for key, value in tuned.items()})
        return
    current = block.state_dict()
    mixed = {
        key: (1 - alpha) * current[key] + alpha * tuned[key].to(current[key].device, current[key].dtype)
        for key in current
    }
    block.load_state_dict(mixed)


def _freeze(module: nn.Module) -> None:
    module.eval()
    for param in module.parameters():
        param.requires_grad_(False)


__all__ = ["LearnYEncoder", "checkpoint_file", "embed", "encoder_name", "vision_module"]
