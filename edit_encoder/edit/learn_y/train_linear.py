"""Train a linear map W on frozen embeddings with diagnosis InfoNCE.

    python -m edit_encoder.edit.learn_y.train_linear --encoder panderm

Pre-computes frozen embeddings once, then trains ``W ∈ R^{d×d}``
(identity init) so ``z_edited = W @ z_frozen`` pulls same-diagnosis
images together. No image loading after the first pass.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_VIZ = _REPO / "run" / "viz_encoder"
if str(_VIZ) not in sys.path:
    sys.path.insert(0, str(_VIZ))

from utils.cases import cases

from edit_vlm.reasonedit.encoders import get_image_encoder
from data_norm.image_norm import load_rgb

from edit_encoder.edit.learn_y.encoder import checkpoint_file
from edit_encoder.edit.learn_y.objectives import make_objective
from edit_encoder.edit.learn_y.train import filter_labels
from edit_encoder.edit.shared.split import describe, get_split
from edit_encoder.edit.unlearn.train import _device, _seed


@dataclass
class LinearConfig:
    encoder: str = "panderm"
    loss: str = "supcon"
    lr: float = 1e-3
    epochs: int = 100
    temperature: float = 0.07
    seed: int = 42
    pool: str = "cls"
    device: str = "cpu"
    patience: int = 10
    batch_size: int = 64
    checkpoint: Path | None = None
    overwrite: bool = False
    top_k: int | None = None
    label_col: str = "y16"


def train_linear(config: LinearConfig) -> Path:
    from edit_encoder.edit.learn_y.data import label_column

    _seed(config.seed)
    config.encoder = config.encoder.lower().strip()
    config.label_col = label_column(config.label_col)
    device = _device(config.device)
    dest = (
        Path(config.checkpoint)
        if config.checkpoint
        else checkpoint_file(
            config.encoder, method="linear", top_k=config.top_k, loss=config.loss,
            label_col=config.label_col,
        )
    )
    if dest.is_file() and not config.overwrite:
        print(f"[learn_y/linear] using cached checkpoint {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)

    full = cases("dscope")
    frame, labels = filter_labels(full, top_k=config.top_k, label_col=config.label_col)
    split = get_split(config.seed)
    print(
        f"[learn_y/linear] shared split · {config.label_col}\n"
        + describe(split, full, config.label_col),
        flush=True,
    )
    train_rows, val_rows = _rows(frame, split["train"]), _rows(frame, split["val"])
    if len(train_rows) < 2:
        raise RuntimeError(f"Only {len(train_rows)} labelled training images")

    base = get_image_encoder(config.encoder, device=device, pool=config.pool)
    base._load()
    print(
        "[learn_y/linear] encoding frozen features first. "
        "W training starts after train and val are cached."
    )
    train_emb, train_labels = _precompute(base, train_rows, config.batch_size, "train", config.label_col)
    val_emb, val_labels = _precompute(base, val_rows, config.batch_size, "val", config.label_col)
    del base

    dim = train_emb.shape[1]
    W = nn.Linear(dim, dim, bias=False).to(device)
    nn.init.eye_(W.weight)
    objective = make_objective(config.loss, dim, labels, config.temperature).to(device)
    obj_params = [p for p in objective.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        list(W.parameters()) + obj_params,
        lr=config.lr,
        weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(config.epochs, 1), eta_min=config.lr * 0.01,
    )
    train_z = torch.from_numpy(train_emb).to(device)
    val_z = torch.from_numpy(val_emb).to(device)
    print(
        f"[learn_y/linear] training W  {dim}x{dim}  diagnoses={len(labels)}  "
        f"train={len(train_rows)} val={len(val_rows)} device={device}"
    )

    history: dict[str, list] = {"epoch": [], "train": [], "val": [], "lr": []}
    best_val = float("inf")
    wait = 0
    for epoch in range(config.epochs):
        lr = optimizer.param_groups[0]["lr"]
        W.train()
        objective.train()
        train_loss = _epoch_loss(W, objective, train_z, train_labels, config.batch_size, optimizer)
        W.eval()
        objective.eval()
        with torch.no_grad():
            val_loss = _epoch_loss(W, objective, val_z, val_labels, config.batch_size, None)
        history["epoch"].append(epoch + 1)
        history["train"].append(train_loss)
        history["val"].append(val_loss)
        history["lr"].append(lr)
        improved = val_loss < best_val
        _print_row(history, improved=improved)
        _save_history(dest, history)
        scheduler.step()
        if improved:
            best_val = val_loss
            wait = 0
            _save(dest, W, config.encoder, loss=config.loss)
        else:
            wait += 1
            if config.patience > 0 and wait >= config.patience:
                print(f"[learn_y/linear] early stop at epoch {epoch + 1}", flush=True)
                break
    if wait == 0:
        _save(dest, W, config.encoder, loss=config.loss)
    print(f"[learn_y/linear] saved {dest}")
    return dest


def _epoch_loss(W, objective, z, labels, batch_size, optimizer):
    updating = optimizer is not None
    indices = list(range(len(z)))
    if updating:
        random.shuffle(indices)
    idx_batches = [indices[s:s + batch_size] for s in range(0, len(indices), batch_size)]
    total, seen = 0.0, 0
    for idx in idx_batches:
        batch_z = z[idx]
        batch_labels = [labels[i] for i in idx]
        if updating:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(updating):
            loss = objective(W(batch_z), batch_labels)
        if updating:
            loss.backward()
            optimizer.step()
        total += float(loss.detach()) * len(idx)
        seen += len(idx)
    return total / seen


def _precompute(encoder, rows, batch_size, split, label_col: str = "y16"):
    embeddings, labels = [], []
    step = max(int(batch_size), 1)
    for start in range(0, len(rows), step):
        batch = rows[start : start + step]
        images = [load_rgb(row["path"]) for row in batch]
        with torch.no_grad():
            embeddings.append(encoder.encode(images).detach().cpu().numpy())
        labels.extend(str(row[label_col]) for row in batch)
        for image in images:
            image.close()
        print(f"  frozen {split} {min(start + step, len(rows))}/{len(rows)}", flush=True)
    return np.concatenate(embeddings, axis=0).astype(np.float32), labels


def _save(path: Path, W: nn.Linear, base: str, loss: str = "supcon") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"type": "linear_map", "base": base, "objective": loss, "W": W.weight.detach().cpu()},
        path,
    )


def _rows(frame, ids):
    by_id = {}
    for row in frame.to_dict("records"):
        by_id[str(row["case_id"])] = row
        by_id[Path(row["path"]).stem] = row
    return [by_id[cid] for cid in ids if cid in by_id]


def _print_row(history, *, improved):
    if len(history["epoch"]) == 1:
        print(f"{'epoch':>5}  {'lr':>8}  {'train':>8}  {'val':>8}", flush=True)
    mark = " *" if improved else ""
    print(
        f"{history['epoch'][-1]:5d}  {history['lr'][-1]:8.1e}  "
        f"{history['train'][-1]:8.4f}  {history['val'][-1]:8.4f}{mark}",
        flush=True,
    )


def _save_history(checkpoint, history):
    path = Path(checkpoint).with_name("history.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, indent=2))


def _parse() -> LinearConfig:
    parser = argparse.ArgumentParser(description="Train a diagnosis linear map")
    parser.add_argument("--encoder", default="panderm", choices=["dinov2", "panderm", "biomedclip", "monet", "dermfm", "dermfm-aligned"])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pool", default="cls", choices=["cls", "mean"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--top-k", type=int, default=None, help="keep only the top-K most prevalent diagnoses")
    parser.add_argument("--label-col", default="y16", help="y16, y_mid, or y3")
    args = parser.parse_args()
    return LinearConfig(
        encoder=args.encoder,
        lr=args.lr,
        epochs=args.epochs,
        temperature=args.temperature,
        seed=args.seed,
        pool=args.pool,
        device=_device(args.device),
        patience=args.patience,
        batch_size=args.batch_size,
        checkpoint=args.checkpoint,
        overwrite=args.overwrite,
        top_k=args.top_k,
        label_col=args.label_col,
    )


if __name__ == "__main__":
    train_linear(_parse())
