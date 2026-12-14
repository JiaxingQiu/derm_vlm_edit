"""One entry point for every learn_y mode.

    from edit_encoder.edit.learn_y.modes import train
    train("last_block", encoder="panderm", device="cuda")
    train("last_block", encoder="panderm", device="cuda", loss="infonce")

The notebook changes ``MODE`` and ``LOSS`` and calls ``train``.
"""

from __future__ import annotations

import re
from pathlib import Path

MODES = ("linear", "last_block", "lora8")
LOSSES = ("supcon", "infonce")


def _parse_lora(mode: str) -> int | None:
    m = re.fullmatch(r"lora(\d+)", mode)
    return int(m.group(1)) if m else None


def train(
    mode: str,
    *,
    encoder: str = "panderm",
    loss: str = "supcon",
    device: str = "cpu",
    seed: int = 42,
    overwrite: bool = False,
    lr: float | None = None,
    epochs: int | None = None,
    patience: int | None = None,
    batch_size: int | None = None,
    temperature: float = 0.07,
    top_k: int | None = None,
    aug: str | None = None,
    label_col: str = "y16",
) -> Path:
    from edit_encoder.edit.learn_y.augment import normalize

    mode = mode.lower().strip()
    aug = normalize(aug)
    lora_rank = _parse_lora(mode)

    if mode == "linear":
        if aug is not None:
            raise ValueError(
                f"aug={aug!r} is available for last_block and lora. "
                "linear fits a map on frozen embeddings."
            )
        from edit_encoder.edit.learn_y.train_linear import LinearConfig, train_linear

        return train_linear(LinearConfig(
            encoder=encoder,
            loss=loss,
            lr=1e-3 if lr is None else lr,
            epochs=100 if epochs is None else epochs,
            temperature=temperature,
            patience=10 if patience is None else patience,
            batch_size=64 if batch_size is None else batch_size,
            seed=seed,
            overwrite=overwrite,
            device=device,
            top_k=top_k,
            label_col=label_col,
        ))

    if mode == "last_block":
        from edit_encoder.edit.learn_y.train_block import BlockConfig, train_block

        return train_block(BlockConfig(
            encoder=encoder,
            loss=loss,
            lr=1e-4 if lr is None else lr,
            epochs=20 if epochs is None else epochs,
            temperature=temperature,
            patience=3 if patience is None else patience,
            batch_size=32 if batch_size is None else batch_size,
            seed=seed,
            overwrite=overwrite,
            device=device,
            top_k=top_k,
            aug=aug,
            label_col=label_col,
        ))

    if lora_rank is not None:
        from edit_encoder.edit.learn_y.train import TrainConfig, train as train_lora

        return train_lora(TrainConfig(
            encoder=encoder,
            loss=loss,
            epochs=20 if epochs is None else epochs,
            rank=lora_rank,
            lr=1e-3 if lr is None else lr,
            temperature=temperature,
            patience=3 if patience is None else patience,
            batch_size=32 if batch_size is None else batch_size,
            seed=seed,
            overwrite=overwrite,
            device=device,
            top_k=top_k,
            aug=aug,
            label_col=label_col,
        ))

    raise ValueError(f"Unknown learn_y mode {mode!r}. Try: linear, last_block, lora8, lora16, ...")
