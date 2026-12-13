"""DermatoLlama vision-tower encoder.

Extracts the vision encoder from DermatoLlama (Llama-3.2-11B-Vision-Instruct)
and pools its hidden states into a fixed embedding.

The vision tower is Mllama's ``vision_model`` — a ViT that processes images
independently of text.  No text prompt is needed.  The LoRA adapter
(DermaVLM/DermatoLLama-full) targets language layers only, so the vision
weights are identical to the base model.

All vision weights live in shard 1 of 5, so we load only that shard (~2 GB)
instead of the full 11B model (~22 GB).

Pooling:
    ``mean_pool``  — average of all patch-token hidden states.
    ``last_token`` — the final token in the sequence (last spatial patch).

HuggingFace id:
    meta-llama/Llama-3.2-11B-Vision-Instruct
"""

from __future__ import annotations

import json
import os
from typing import List, Union

import torch
from PIL import Image

from .base import ImageEncoder

_BASE = "meta-llama/Llama-3.2-11B-Vision-Instruct"


def _hf_token():
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


class DermatoLlamaEncoder(ImageEncoder):
    """Vision-tower encoder from DermatoLlama.

    Loads only the vision encoder weights (shard 1 of 5) via
    ``MllamaVisionModel``, avoiding the full 11B model.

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
        from transformers import AutoImageProcessor, MllamaVisionModel
        # Not exported from transformers.__init__ in 4.57.1.
        from transformers.models.mllama.configuration_mllama import MllamaVisionConfig

        token = _hf_token()

        print(f"[DermatoLlamaEncoder] Loading vision tower from {_BASE} ...")

        idx_path = hf_hub_download(_BASE, "model.safetensors.index.json", token=token)
        with open(idx_path) as f:
            weight_map = json.load(f)["weight_map"]

        vision_keys = {k: v for k, v in weight_map.items() if k.startswith("vision_model.")}
        shard_name = next(iter(vision_keys.values()))
        shard_path = hf_hub_download(_BASE, shard_name, token=token)

        all_weights = load_file(shard_path)
        prefix = "vision_model."
        vision_sd = {k[len(prefix):]: v for k, v in all_weights.items() if k.startswith(prefix)}
        del all_weights

        cfg_path = hf_hub_download(_BASE, "config.json", token=token)
        with open(cfg_path) as f:
            full_cfg = json.load(f)
        vision_cfg = MllamaVisionConfig(**full_cfg["vision_config"])

        model = MllamaVisionModel(vision_cfg)
        model.load_state_dict(vision_sd, strict=True)
        del vision_sd
        model.eval()
        if self._device.type == "cuda":
            model = model.half()
        self._model = model.to(self._device)
        # Final vector concatenates the last layer with intermediate layers.
        self._dim = int(vision_cfg.vision_output_dim)

        proc_kw = {}
        if token:
            proc_kw["token"] = token
        self._processor = AutoImageProcessor.from_pretrained(_BASE, **proc_kw)

        print(f"[DermatoLlamaEncoder] Loaded ({self._dim}-d, pool={self._pool})")

    def _encode_one(self, image: Image.Image) -> torch.Tensor:
        """Encode a single image → ``[1, dim]``.

        MllamaImageProcessor treats a list of images as *concurrent images
        within one prompt*, not as a batch, so we process one at a time.
        """
        image = image.convert("RGB") if image.mode != "RGB" else image
        batch = self._processor(images=[image], return_tensors="pt")
        pv = batch["pixel_values"].to(self._device)
        ar_ids = batch["aspect_ratio_ids"].to(self._device)
        ar_mask = batch["aspect_ratio_mask"].to(self._device)
        hidden = self._model(pixel_values=pv, aspect_ratio_ids=ar_ids,
                             aspect_ratio_mask=ar_mask).last_hidden_state
        # hidden: [1, 1, tiles, patches, 7680]
        valid = (ar_mask > 0).to(hidden.dtype)  # [1, 1, tiles]
        if self._pool == "mean_pool":
            weights = valid[..., None, None]      # [1, 1, tiles, 1, 1]
            total = (hidden * weights).sum(dim=(1, 2, 3))
            count = weights.sum(dim=(1, 2, 3)).clamp(min=1)
            return total / count                  # [1, 7680]
        # last_token: last patch of last valid tile
        return hidden[:, 0, -1, -1, :].unsqueeze(0)

    @torch.no_grad()
    def encode(self, images: Union[List[Image.Image], Image.Image]) -> torch.Tensor:
        self._load()
        rows = [self._encode_one(img) for img in self._ensure_list(images)]
        out = torch.cat(rows, dim=0).float()
        # fp16 inference can produce inf in the 7680-d concatenated vector.
        out = torch.nan_to_num(out, nan=0.0, posinf=1e6, neginf=-1e6)
        return out

    @property
    def dim(self) -> int:
        self._load()
        return self._dim

    @property
    def name(self) -> str:
        return f"dermatollama_{self._pool}"
