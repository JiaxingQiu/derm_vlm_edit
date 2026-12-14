"""LoRA on the attention projections of the last transformer block.

The update is ``W + alpha · B A``. ``alpha = 0`` is the frozen encoder.
``alpha = 1`` is the trained adapter. ``B`` starts at zero, so a new adapter
matches the pretrained encoder until it is trained.

The target path used by I-JEPA, DINO, and BYOL reads an EMA copy of ``A`` and
``B``. A forward pre-hook detaches the input of the last block, so the frozen
trunk is not stored for backward.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.utils.parametrize import register_parametrization


_ATTENTION = ("attn", "attention", "self_attn")
_PROJECTION = {"qkv", "query", "key", "value", "q_proj", "k_proj", "v_proj", "proj", "out_proj", "dense"}


class LoRADelta(nn.Module):
    """Adds ``alpha · B A`` to a weight of shape ``[out, in]``."""

    def __init__(self, out_features: int, in_features: int, rank: int, *, device, dtype):
        super().__init__()
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        self.A = nn.Parameter(torch.empty(rank, in_features, device=device, dtype=dtype))
        self.B = nn.Parameter(torch.zeros(out_features, rank, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.register_buffer("A_ema", self.A.detach().clone())
        self.register_buffer("B_ema", self.B.detach().clone())
        self.alpha = 1.0
        self.use_target = False

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        if self.alpha == 0:
            return weight
        A = self.A_ema if self.use_target else self.A
        B = self.B_ema if self.use_target else self.B
        return weight + self.alpha * (B @ A)


def attach(module: nn.Module, rank: int) -> dict[str, LoRADelta]:
    """Put a LoRA on the last block's attention projections.

    Returns ``{module path: adapter}`` relative to ``module``.
    """
    for child in module.modules():
        if isinstance(child, LoRADelta):
            raise RuntimeError("LoRA is already attached to this module")
    prefix, blocks = _last_blocks(module)
    index = len(blocks) - 1
    block = blocks[index]
    attention_name, attention = _attention(block)
    adapters: dict[str, LoRADelta] = {}
    for relative, linear in _projections(attention):
        path = f"{prefix}.{index}.{attention_name}.{relative}"
        adapters[path] = _register(linear, "weight", rank)
    if isinstance(getattr(attention, "in_proj_weight", None), nn.Parameter):
        path = f"{prefix}.{index}.{attention_name}"
        adapters[path] = _register(attention, "in_proj_weight", rank)
    if not adapters:
        raise RuntimeError(
            f"Last block {type(block).__name__} has no attention projection to adapt"
        )
    block.register_forward_pre_hook(_detach_input)
    owned = {id(param) for adapter in adapters.values() for param in adapter.parameters()}
    for param in module.parameters():
        if id(param) not in owned:
            param.requires_grad_(False)
    module.eval()
    return adapters


def set_alpha(adapters: dict[str, LoRADelta], alpha: float) -> None:
    for adapter in adapters.values():
        adapter.alpha = float(alpha)


def set_target_mode(adapters: dict[str, LoRADelta], enabled: bool) -> None:
    for adapter in adapters.values():
        adapter.use_target = bool(enabled)


@torch.no_grad()
def update_target(adapters: dict[str, LoRADelta], decay: float) -> None:
    for adapter in adapters.values():
        adapter.A_ema.mul_(decay).add_(adapter.A, alpha=1 - decay)
        adapter.B_ema.mul_(decay).add_(adapter.B, alpha=1 - decay)


def adapter_parameters(adapters: dict[str, LoRADelta]) -> list[nn.Parameter]:
    return [param for adapter in adapters.values() for param in (adapter.A, adapter.B)]


def save(
    path: Path,
    adapters: dict[str, LoRADelta],
    *,
    base: str,
    objective: str,
    rank: int,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = {
        "base": base,
        "objective": objective,
        "rank": int(rank),
        "adapters": {
            name: {"A": adapter.A.detach().cpu(), "B": adapter.B.detach().cpu()}
            for name, adapter in adapters.items()
        },
    }
    torch.save(blob, path)


def load_weights(adapters: dict[str, LoRADelta], blob: dict) -> None:
    saved = blob["adapters"]
    missing = sorted(set(adapters) - set(saved))
    unexpected = sorted(set(saved) - set(adapters))
    if missing or unexpected:
        raise RuntimeError(
            "Checkpoint adapters do not match this encoder. "
            f"Missing {missing[:4]}, unexpected {unexpected[:4]}"
        )
    with torch.no_grad():
        for name, adapter in adapters.items():
            A = saved[name]["A"].to(device=adapter.A.device, dtype=adapter.A.dtype)
            B = saved[name]["B"].to(device=adapter.B.device, dtype=adapter.B.dtype)
            if A.shape != adapter.A.shape or B.shape != adapter.B.shape:
                raise RuntimeError(
                    f"Rank mismatch for {name}: checkpoint {tuple(A.shape)} "
                    f"vs adapter {tuple(adapter.A.shape)}"
                )
            adapter.A.copy_(A)
            adapter.B.copy_(B)
            adapter.A_ema.copy_(A)
            adapter.B_ema.copy_(B)


def read_checkpoint(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _register(module: nn.Module, weight_name: str, rank: int) -> LoRADelta:
    weight = getattr(module, weight_name)
    delta = LoRADelta(
        weight.shape[0],
        weight.shape[1],
        rank,
        device=weight.device,
        dtype=weight.dtype,
    )
    register_parametrization(module, weight_name, delta)
    weight.requires_grad_(False)
    return delta


def _last_blocks(module: nn.Module) -> tuple[str, nn.ModuleList]:
    found = []
    lists = []
    for name, child in module.named_modules():
        if not isinstance(child, nn.ModuleList):
            continue
        lists.append(name or "<root>")
        if len(child) >= 2 and _is_block(child[-1]):
            found.append((name.count("."), name, child))
    if not found:
        shown = ", ".join(lists[:8]) or "none"
        raise RuntimeError(
            f"No transformer blocks under {type(module).__name__}. ModuleLists: {shown}"
        )
    found.sort(key=lambda item: (item[0], item[1]))
    _, name, blocks = found[-1]
    return name, blocks


def _is_block(module: nn.Module) -> bool:
    return any(hasattr(module, name) for name in _ATTENTION)


def _attention(block: nn.Module) -> tuple[str, nn.Module]:
    for name in _ATTENTION:
        if hasattr(block, name):
            return name, getattr(block, name)
    raise RuntimeError(f"{type(block).__name__} has no attention module")


def _projections(attention: nn.Module) -> list[tuple[str, nn.Linear]]:
    found = []
    for name, child in attention.named_modules():
        leaf = name.split(".")[-1]
        if name and isinstance(child, nn.Linear) and leaf in _PROJECTION:
            found.append((name, child))
    return found


def _detach_input(_module: nn.Module, inputs):
    return tuple(value.detach() if torch.is_tensor(value) else value for value in inputs)
