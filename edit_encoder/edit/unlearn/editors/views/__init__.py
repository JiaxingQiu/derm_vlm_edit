"""View-agreement editor.

The LoRA, the view sampler, and the BYOL / DINO / I-JEPA objectives stay in
``edit_encoder.edit.unlearn.train``, ``views``, and ``objectives``. This class is
the ``fit`` / ``apply`` face the shared runner calls. It does not read
diagnosis labels or the spurious-label CSV.
"""

from __future__ import annotations

from pathlib import Path


class ViewsEditor:
    """``views_byol``, ``views_dino``, or ``views_jepa``. The name chooses the objective."""

    direction = "unlearn"

    def __init__(self, objective: str = "byol"):
        from edit_encoder.edit.unlearn.objectives import canonical_objective

        self.objective = canonical_objective(objective)
        self.name = f"views_{self.objective}"

    def fit(
        self,
        *,
        encoder: str = "panderm",
        objective: str | None = None,
        epochs: int = 20,
        rank: int = 8,
        lr: float = 1e-3,
        patience: int = 3,
        seed: int = 42,
        batch_size: int = 8,
        device: str | None = None,
        overwrite: bool = False,
        n_views: int = 25,
        **_ignored,
    ) -> Path:
        del objective
        from edit_encoder.edit.unlearn.train import TrainConfig, _device, train
        from edit_encoder.edit.unlearn.views import ViewConfig

        return train(TrainConfig(
            encoder=encoder,
            objective=self.objective,
            epochs=epochs,
            rank=rank,
            lr=lr,
            patience=patience,
            seed=seed,
            batch_size=batch_size,
            device=_device(device),
            overwrite=overwrite,
            views=ViewConfig(n=n_views),
        ))

    def apply(
        self,
        checkpoint: Path | None = None,
        *,
        encoder: str = "panderm",
        objective: str | None = None,
        seed: int = 42,
        subsample: int = 0,
        batch_size: int = 32,
        eval_batch: int | None = None,
        device: str | None = None,
        **_ignored,
    ) -> dict:
        del objective
        from edit_encoder.edit.unlearn.eval import evaluate

        return evaluate(
            encoder,
            self.objective,
            checkpoint=checkpoint,
            subsample=subsample,
            seed=seed,
            batch_size=eval_batch or batch_size,
            device=device,
        )
