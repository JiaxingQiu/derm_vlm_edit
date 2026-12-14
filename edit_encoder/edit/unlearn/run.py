#!/usr/bin/env python3
"""Train an UnpredEmb LoRA adapter and evaluate kNN diagnosis consistency.

Mirrors the notebook pipeline (run.ipynb) for use in sbatch jobs::

    python -m edit_encoder.edit.unlearn.run --encoder panderm --objective byol
    python -m edit_encoder.edit.unlearn.run --encoder dinov2  --n-views 30 --epochs 30
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch

from edit_encoder.edit.unlearn.eval import evaluate
from edit_encoder.edit.unlearn.train import TrainConfig, train
from edit_encoder.edit.unlearn.views import ViewConfig


def main():
    ap = argparse.ArgumentParser(description="UnpredEmb: train + evaluate")

    ap.add_argument("--encoder", default="panderm",
                    choices=["dinov2", "panderm", "biomedclip"])
    ap.add_argument("--objective", default="byol",
                    choices=["byol", "dino", "jepa"])

    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--n-train", type=int, default=50)
    ap.add_argument("--n-val", type=int, default=20)
    ap.add_argument("--subsample", type=int, default=100,
                    help="0 scores every eval image")
    ap.add_argument("--train-batch", type=int, default=8,
                    help="Images per training step. Each image brings all of its views.")
    ap.add_argument("--batch", type=int, default=50, help="Images per eval forward")

    ap.add_argument("--n-views", type=int, default=25)
    ap.add_argument("--crop-prob", type=float, default=0.7,
                    help="Probability of a crop. The full frame gets the rest.")
    ap.add_argument("--hair-prob", type=float, default=0.4)
    ap.add_argument("--marker-prob", type=float, default=0.3)
    ap.add_argument("--no-crops", action="store_true")

    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--device", default=None)

    args = ap.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    views = ViewConfig(
        n=args.n_views,
        crop=not args.no_crops,
        crop_prob=args.crop_prob,
        hair_prob=args.hair_prob,
        marker_prob=args.marker_prob,
    )

    print(f"[unpredemb] {device}  encoder={args.encoder}  objective={args.objective}"
          f"  views={views.n}+1  epochs={args.epochs}  rank={args.rank}", flush=True)

    checkpoint = train(TrainConfig(
        encoder=args.encoder,
        objective=args.objective,
        epochs=args.epochs,
        rank=args.rank,
        lr=args.lr,
        patience=args.patience,
        n_train=args.n_train,
        n_val=args.n_val,
        batch_size=args.train_batch,
        seed=args.seed,
        overwrite=args.overwrite,
        device=device,
        views=views,
    ))

    evaluate(
        args.encoder,
        args.objective,
        checkpoint=checkpoint,
        subsample=args.subsample,
        seed=args.seed,
        n_train=args.n_train,
        n_val=args.n_val,
        batch_size=args.batch,
        device=device,
    )


if __name__ == "__main__":
    main()
