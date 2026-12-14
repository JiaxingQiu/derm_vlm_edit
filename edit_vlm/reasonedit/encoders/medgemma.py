"""MedGemma vision-tower encoder.

Extracts the SigLIP vision encoder from MedGemma (google/medgemma-1.5-4b-it)
and pools its hidden states into a fixed embedding.

The vision tower is ``vision_tower.vision_model`` — a SigLIP ViT that
processes images independently of text.  No text prompt is needed.

All vision weights live in shard 1 of 2, so we load only that shard
instead of the full 4B model.

Pooling:
    ``mean_pool``  — average of all patch-token hidden states.
    ``last_token`` — the final token in the sequence (last spatial patch).

HuggingFace id:
    google/medgemma-1.5-4b-it
"""

from __future__ import annotations

import json
import os
from typing import List, Union

import torch
from PIL import Image

from .base import ImageEncoder

_MODEL_ID = "google/medgemma-1.5-4b-it"


def _hf_token():
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


class MedGemmaEncoder(ImageEncoder):
    """Vision-tower encoder from MedGemma.

    Loads only the SigLIP vision encoder weights (shard 1 of 2), avoiding
    the full 4B model.

    Args:
        pool: ``"mean_pool"`` or ``"last_token"``.
        device: torch device.
    """

    def __init__(
        self,
        pool: str = "mean_pool",
        device: Union[str, torch.device] = "cpu",
    ):
        if pool not in ("mean_pool", "last_token"):
            raise ValueError(f"pool must be mean_pool or last_token, got {pool!r}")
        self._pool = pool
        self._device = torch.device(device) if isinstance(device, str) else device
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is not None:
            return
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from transformers import AutoImageProcessor, SiglipVisionConfig, SiglipVisionModel

        token = _hf_token()

        print(f"[MedGemmaEncoder] Loading vision tower from {_MODEL_ID} ...")

        idx_path = hf_hub_download(_MODEL_ID, "model.safetensors.index.json", token=token)
        with open(idx_path) as f:
            weight_map = json.load(f)["weight_map"]

        # SiglipVisionModel keeps the tower under ``vision_model``.
        prefix = "vision_tower."
        vision_keys = {k: v for k, v in weight_map.items() if k.startswith(prefix + "vision_model.")}
        shard_name = next(iter(vision_keys.values()))
        shard_path = hf_hub_download(_MODEL_ID, shard_name, token=token)

        all_weights = load_file(shard_path)
        keep = prefix + "vision_model."
        vision_sd = {k[len(prefix):]: v for k, v in all_weights.items() if k.startswith(keep)}
        del all_weights

        cfg_path = hf_hub_download(_MODEL_ID, "config.json", token=token)
        with open(cfg_path) as f:
            full_cfg = json.load(f)
        vision_cfg = SiglipVisionConfig(**full_cfg["vision_config"])

        model = SiglipVisionModel(vision_cfg)
        model.load_state_dict(vision_sd, strict=True)
        del vision_sd
        model.eval()
        if self._device.type == "cuda":
            model = model.half()
        self._model = model.to(self._device)
        self._dim = int(vision_cfg.hidden_size)

        proc_kw = {}
        if token:
            proc_kw["token"] = token
        self._processor = AutoImageProcessor.from_pretrained(_MODEL_ID, **proc_kw)

        print(f"[MedGemmaEncoder] Loaded ({self._dim}-d, pool={self._pool})")

    def _pixels(self, images: List[Image.Image]) -> torch.Tensor:
        images = [img.convert("RGB") if img.mode != "RGB" else img for img in images]
        batch = self._processor(images=images, return_tensors="pt")
        return batch["pixel_values"].to(self._device)

    @torch.no_grad()
    def encode(self, images: Union[List[Image.Image], Image.Image]) -> torch.Tensor:
        self._load()
        pixels = self._pixels(self._ensure_list(images))
        out = self._model(pixel_values=pixels)
        hidden = out.last_hidden_state  # [B, seq, dim]
        if self._pool == "mean_pool":
            emb = hidden.mean(dim=1)
        else:
            emb = hidden[:, -1, :]
        emb = emb.float()
        emb = torch.nan_to_num(emb, nan=0.0, posinf=1e6, neginf=-1e6)
        return emb

    @property
    def dim(self) -> int:
        self._load()
        return self._dim

    @property
    def name(self) -> str:
        return f"medgemma_{self._pool}"
