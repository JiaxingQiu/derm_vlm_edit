#!/usr/bin/env python3
"""Train a diagnosis InfoNCE LoRA and cache its embeddings.

    python -m edit_encoder.learn_y.run --encoder panderm
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch

from edit_encoder.learn_y.eval import evaluate
from edit_encoder.learn_y.train import TrainConfig, train
from edit_encoder.unlearn.train import N_TRAIN, N_VAL, _device


def main():
    parser = argparse.ArgumentParser(description="learn_y: train diagnosis InfoNCE and evaluate")
    parser.add_argument("--encoder", default="panderm", choices=["dinov2", "panderm", "biomedclip"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-train", type=int, default=N_TRAIN)
    parser.add_argument("--n-val", type=int, default=N_VAL)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch", type=int, default=32)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    device = _device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[learn_y] {device}  encoder={args.encoder}  epochs={args.epochs}", flush=True)
    checkpoint = train(TrainConfig(
        encoder=args.encoder,
        epochs=args.epochs,
        rank=args.rank,
        lr=args.lr,
        temperature=args.temperature,
        patience=args.patience,
        n_train=args.n_train,
        n_val=args.n_val,
        batch_size=args.batch_size,
        seed=args.seed,
        overwrite=args.overwrite,
        device=device,
    ))
    evaluate(
        args.encoder,
        checkpoint=checkpoint,
        seed=args.seed,
        n_train=args.n_train,
        n_val=args.n_val,
        batch_size=args.eval_batch,
        device=device,
    )


if __name__ == "__main__":
    main()
