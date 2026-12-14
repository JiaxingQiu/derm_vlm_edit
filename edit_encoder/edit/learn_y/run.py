#!/usr/bin/env python3
"""Train a diagnosis-supervised encoder edit and cache its embeddings.

    python -m edit_encoder.edit.learn_y.run --method last_block --loss supcon
    python -m edit_encoder.edit.learn_y.run --method linear     --loss infonce
    python -m edit_encoder.edit.learn_y.run --method lora8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch

from edit_encoder.edit.learn_y.eval import evaluate
from edit_encoder.edit.learn_y.modes import train
from edit_encoder.edit.unlearn.train import N_TRAIN, N_VAL, _device


def main():
    parser = argparse.ArgumentParser(description="learn_y: train and evaluate")
    parser.add_argument("--encoder", default="panderm", choices=["dinov2", "panderm", "biomedclip", "monet", "dermfm", "dermfm-aligned"])
    parser.add_argument("--method", default="last_block", help="linear | last_block | lora8 | lora16 | ...")
    parser.add_argument("--loss", default="supcon", choices=["supcon", "infonce"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-train", type=int, default=N_TRAIN)
    parser.add_argument("--n-val", type=int, default=N_VAL)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-batch", type=int, default=32)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--aug", default=None, choices=["mixup", "mixup_adapt", "interp_pixel"])
    parser.add_argument("--label-col", default="y16", help="training label: y16, y_mid, or y3")
    parser.add_argument("--eval-col", default=None, help="retrieval column; default is the training label")
    parser.add_argument(
        "--top-k-eval",
        default="unset",
        help="K most common eval classes in the first table. 0 scores every class only.",
    )
    args = parser.parse_args()
    device = _device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    method = args.method.lower().strip()
    eval_col = args.eval_col or args.label_col

    print(
        f"[learn_y] {device}  encoder={args.encoder}  method={method}  loss={args.loss}"
        + (f"  aug={args.aug}" if args.aug else "")
        + f"  train={args.label_col}  eval={eval_col}",
        flush=True,
    )

    checkpoint = train(
        method,
        encoder=args.encoder,
        loss=args.loss,
        device=device,
        seed=args.seed,
        overwrite=args.overwrite,
        lr=args.lr,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        temperature=args.temperature,
        aug=args.aug,
        label_col=args.label_col,
    )

    evaluate(
        args.encoder,
        method=method,
        checkpoint=checkpoint,
        seed=args.seed,
        n_train=args.n_train,
        n_val=args.n_val,
        batch_size=args.eval_batch,
        device=device,
        loss=args.loss,
        aug=args.aug,
        label_col=args.label_col,
        eval_col=args.eval_col,
        top_k_eval=_top_k_eval(args.top_k_eval),
    )


def _top_k_eval(value: str):
    text = str(value).strip().lower()
    if text == "unset":
        from edit_encoder.edit.learn_y.eval import _UNSET

        return _UNSET
    if text in {"", "0", "none", "all"}:
        return None
    return int(text)


if __name__ == "__main__":
    main()
