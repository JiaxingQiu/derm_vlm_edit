"""Shared fit/apply for every learn_y editor.

``fit`` calls the existing trainer for that mode. ``apply`` calls the
existing kNN eval. The mode name is the only difference between editors.
"""

from __future__ import annotations

from pathlib import Path


_OMITTED = object()


class LearnYEditor:
    direction = "learn_y"

    def __init__(self, name: str):
        self.name = name

    def fit(
        self,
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
        **_ignored,
    ) -> Path:
        from edit_encoder.edit.learn_y.modes import train
        from edit_encoder.edit.unlearn.train import _device

        if "train_y" in _ignored:
            label_col = _ignored.pop("train_y")
        return train(
            self.name,
            encoder=encoder,
            loss=loss,
            device=_device(device),
            seed=seed,
            overwrite=overwrite,
            lr=lr,
            epochs=epochs,
            patience=patience,
            batch_size=batch_size,
            temperature=temperature,
            top_k=top_k,
            aug=aug,
            label_col=label_col,
        )

    def apply(
        self,
        checkpoint: Path | None = None,
        *,
        encoder: str = "panderm",
        loss: str | None = None,
        seed: int = 42,
        batch_size: int = 32,
        eval_batch: int | None = None,
        device: str | None = None,
        top_k: int | None = None,
        aug: str | None = None,
        label_col: str = "y16",
        eval_col: str | None = None,
        top_k_eval=_OMITTED,
        score: bool = True,
        **_ignored,
    ) -> dict:
        from edit_encoder.edit.learn_y.eval import evaluate

        if "train_y" in _ignored:
            label_col = _ignored.pop("train_y")
        if "eval_y" in _ignored:
            eval_col = _ignored.pop("eval_y")
        kwargs = dict(
            method=self.name,
            loss=loss,
            checkpoint=checkpoint,
            seed=seed,
            batch_size=eval_batch or 32,
            device=device,
            top_k=top_k,
            aug=aug,
            label_col=label_col,
            eval_col=eval_col,
            score=score,
        )
        if top_k_eval is not _OMITTED:
            kwargs["top_k_eval"] = top_k_eval
        return evaluate(encoder, **kwargs)
