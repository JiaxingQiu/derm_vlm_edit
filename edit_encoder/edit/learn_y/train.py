"""Finetune a last-block LoRA with diagnosis InfoNCE.

    python -m edit_encoder.edit.learn_y.train --encoder panderm

The base encoder stays frozen. The checkpoint is the adapter only.
Diagnosis prototypes are training-only and are not saved.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_VIZ = _REPO / "run" / "viz_encoder"
if str(_VIZ) not in sys.path:
    sys.path.insert(0, str(_VIZ))

from utils.cases import cases

from edit_vlm.reasonedit.encoders import get_image_encoder
from data_norm.image_norm import load_rgb

from edit_encoder.edit.learn_y.augment import balance_summary, normalize, setup
from edit_encoder.edit.learn_y.data import filter_labels, label_column
from edit_encoder.edit.learn_y.encoder import checkpoint_file, embed, vision_module
from edit_encoder.edit.learn_y.objectives import make_objective
from edit_encoder.edit.shared.lora import adapter_parameters, attach, save
from edit_encoder.edit.shared.split import describe, get_split
from edit_encoder.edit.unlearn.train import N_TRAIN, N_VAL, _device, _seed


@dataclass
class TrainConfig:
    encoder: str = "panderm"
    loss: str = "supcon"
    rank: int = 8
    lr: float = 1e-3
    epochs: int = 20
    temperature: float = 0.07
    seed: int = 42
    pool: str = "cls"
    device: str = "cpu"
    n_train: int = N_TRAIN
    n_val: int = N_VAL
    patience: int = 3
    batch_size: int = 32
    checkpoint: Path | None = None
    overwrite: bool = False
    top_k: int | None = None
    aug: str | None = None
    label_col: str = "y16"


def train(config: TrainConfig) -> Path:
    _seed(config.seed)
    config.encoder = config.encoder.lower().strip()
    config.label_col = label_column(config.label_col)
    device = _device(config.device)
    method = f"lora{config.rank}"
    config.aug = normalize(config.aug)
    destination = Path(config.checkpoint) if config.checkpoint else checkpoint_file(
        config.encoder, method=method, top_k=config.top_k, loss=config.loss, aug=config.aug,
        label_col=config.label_col,
    )
    if destination.is_file() and not config.overwrite:
        print(f"[learn_y] using cached adapter {destination}")
        return destination

    full = cases("dscope")
    frame, labels = filter_labels(full, top_k=config.top_k, label_col=config.label_col)
    split = get_split(config.seed)
    print(
        f"[learn_y] shared split · {config.label_col}\n"
        + describe(split, full, config.label_col),
        flush=True,
    )
    train_rows, val_rows = _rows(frame, split["train"]), _rows(frame, split["val"])
    if len(train_rows) < 2:
        raise RuntimeError(f"Only {len(train_rows)} labeled training images")
    encoder = get_image_encoder(config.encoder, device=device, pool=config.pool)
    encoder._load()
    _freeze(encoder._model)
    adapters = attach(vision_module(encoder), config.rank)
    objective = make_objective(config.loss, encoder.dim, labels, config.temperature).to(device)
    parameters = adapter_parameters(adapters) + [p for p in objective.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(config.epochs, 1), eta_min=config.lr * 0.01,
    )
    print(
        f"[learn_y] {config.encoder} {config.loss}  label={config.label_col}  diagnoses={len(labels)}  "
        f"train={len(train_rows)} val={len(val_rows)} batch={config.batch_size} device={device}"
        + (f" aug={config.aug}" if config.aug else "")
    )
    plan = None
    if config.aug:
        plan = setup(config.aug, train_rows, config.label_col)
        if plan.aug == "mixup":
            plan.load_bank(encoder, train_rows, max(int(config.batch_size), 1))
        print(balance_summary(train_rows, config.label_col), flush=True)
    history = {"epoch": [], "train": [], "val": [], "lr": []}
    best_val = float("inf")
    wait = 0
    for epoch in range(config.epochs):
        if plan is not None and plan.aug == "mixup_adapt":
            plan.load_bank(encoder, train_rows, max(int(config.batch_size), 1))
        lr = optimizer.param_groups[0]["lr"]
        train_loss = _mean_loss(encoder, objective, train_rows, config, optimizer=optimizer, plan=plan)
        val_loss = _mean_loss(encoder, objective, val_rows, config, optimizer=None)
        history["epoch"].append(epoch + 1)
        history["train"].append(train_loss)
        history["val"].append(val_loss)
        history["lr"].append(lr)
        improved = val_loss < best_val
        _print_row(history, improved=improved)
        _save_history(destination, history)
        scheduler.step()
        if improved:
            best_val = val_loss
            wait = 0
            save(destination, adapters, base=config.encoder, objective=method, rank=config.rank)
        else:
            wait += 1
            if config.patience > 0 and wait >= config.patience:
                print(f"[learn_y] early stop at epoch {epoch + 1}", flush=True)
                break
    if wait == 0:
        save(destination, adapters, base=config.encoder, objective=method, rank=config.rank)
    print(f"[learn_y] saved {destination}")
    return destination


def _rows(frame, ids: list[str]) -> list[dict]:
    by_id = {}
    for row in frame.to_dict("records"):
        by_id[str(row["case_id"])] = row
        by_id[Path(row["path"]).stem] = row
    return [by_id[case_id] for case_id in ids if case_id in by_id]


def _mean_loss(encoder, objective, rows, config, *, optimizer, plan=None) -> float:
    updating = optimizer is not None
    objective.train(updating)
    if not updating:
        plan = None
    if not rows:
        return float("nan")
    step = max(int(config.batch_size), 1)
    order = list(rows)
    if updating:
        random.shuffle(order)
    batches = [order[start:start + step] for start in range(0, len(order), step)]
    total = 0.0
    seen = 0
    for batch in batches:
        images = [load_rgb(row["path"]) for row in batch]
        labels = [str(row[config.label_col]) for row in batch]
        paths = [row["path"] for row in batch]
        if plan is not None:
            images, labels = plan.add_images(images, labels, paths)
        if updating:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(updating):
            online = embed(encoder, images, chunk=len(images))
            if plan is not None:
                online, labels = plan.add_embeddings(online, labels, paths)
            loss = objective(online, labels)
        if updating:
            loss.backward()
            optimizer.step()
        total += float(loss.detach()) * len(labels)
        seen += len(labels)
        for image in images:
            image.close()
    return total / seen


def _print_row(history: dict, *, improved: bool) -> None:
    if len(history["epoch"]) == 1:
        print(f"{'epoch':>5}  {'lr':>8}  {'train':>8}  {'val':>8}", flush=True)
    mark = " *" if improved else ""
    print(
        f"{history['epoch'][-1]:5d}  {history['lr'][-1]:8.1e}  "
        f"{history['train'][-1]:8.4f}  {history['val'][-1]:8.4f}{mark}",
        flush=True,
    )


def _save_history(checkpoint: Path, history: dict) -> None:
    path = checkpoint.with_name("history.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, indent=2))


def _freeze(module) -> None:
    module.eval()
    for param in module.parameters():
        param.requires_grad_(False)


def _parse() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train a diagnosis InfoNCE LoRA")
    parser.add_argument("--encoder", default="panderm", choices=["dinov2", "panderm", "biomedclip", "monet", "dermfm", "dermfm-aligned"])
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pool", default="cls", choices=["cls", "mean"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--n-train", type=int, default=N_TRAIN)
    parser.add_argument("--n-val", type=int, default=N_VAL)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--top-k", type=int, default=None, help="keep only the top-K most prevalent diagnoses")
    parser.add_argument("--aug", default=None, choices=["mixup", "mixup_adapt", "interp_pixel"])
    parser.add_argument("--label-col", default="y16", help="y16, y_mid, or y3")
    args = parser.parse_args()
    return TrainConfig(
        encoder=args.encoder,
        rank=args.rank,
        lr=args.lr,
        epochs=args.epochs,
        temperature=args.temperature,
        seed=args.seed,
        pool=args.pool,
        device=_device(args.device),
        n_train=args.n_train,
        n_val=args.n_val,
        patience=args.patience,
        batch_size=args.batch_size,
        checkpoint=args.checkpoint,
        overwrite=args.overwrite,
        top_k=args.top_k,
        aug=args.aug,
        label_col=args.label_col,
    )


if __name__ == "__main__":
    train(_parse())
