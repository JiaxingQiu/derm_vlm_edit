"""Finetune a last-block LoRA with diagnosis InfoNCE.

    python -m edit_encoder.learn_y.train --encoder panderm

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

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_VIZ = _REPO / "viz"
if str(_VIZ) not in sys.path:
    sys.path.insert(0, str(_VIZ))

from utils.cases import cases

from reasonedit.encoders import get_image_encoder
from reasonedit.encoders.images import load_rgb

from edit_encoder.learn_y.augment import expand_embeddings, expand_images, normalize, partners_for
from edit_encoder.learn_y.data import filter_labels
from edit_encoder.learn_y.encoder import checkpoint_file, embed, vision_module
from edit_encoder.learn_y.objectives import make_objective
from edit_encoder.shared.lora import adapter_parameters, attach, save
from edit_encoder.shared.split import describe, get_split
from edit_encoder.unlearn.train import N_TRAIN, N_VAL, _device, _seed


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
    balanced: bool = False
    top_k: int | None = None
    aug: str | None = None


def train(config: TrainConfig) -> Path:
    _seed(config.seed)
    config.encoder = config.encoder.lower().strip()
    device = _device(config.device)
    method = f"lora{config.rank}"
    config.aug = normalize(config.aug)
    destination = Path(config.checkpoint) if config.checkpoint else checkpoint_file(
        config.encoder, method=method, top_k=config.top_k, loss=config.loss, aug=config.aug,
    )
    if destination.is_file() and not config.overwrite:
        print(f"[learn_y] using cached adapter {destination}")
        return destination

    frame, labels = filter_labels(cases("dscope"), top_k=config.top_k)
    split = get_split(config.seed)
    print("[learn_y] shared split\n" + describe(split), flush=True)
    train_rows, val_rows = _rows(frame, split["train"]), _rows(frame, split["val"])
    partners = partners_for(config.aug, train_rows)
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
        f"[learn_y] {config.encoder} {config.loss}  diagnoses={len(labels)}  "
        f"train={len(train_rows)} val={len(val_rows)} batch={config.batch_size} device={device}"
        + (f" aug={config.aug}" if config.aug else "")
    )
    history = {"epoch": [], "train": [], "val": [], "lr": []}
    best_val = float("inf")
    wait = 0
    for epoch in range(config.epochs):
        lr = optimizer.param_groups[0]["lr"]
        train_loss = _mean_loss(encoder, objective, train_rows, config, optimizer=optimizer, partners=partners)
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


def _balanced_batches(rows, batch_size: int) -> list[list[dict]]:
    """Build class-balanced batches for training.

    Each batch draws ``ceil(batch_size / n_classes)`` samples per class
    (with replacement for rare classes), so every class appears ≥2 times.
    Total samples per epoch ≈ original dataset size (rounded to whole batches).
    """
    from collections import defaultdict
    by_class: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_class[str(row["y16"])].append(row)
    classes = sorted(by_class)
    n_classes = len(classes)
    per_class = max(batch_size // n_classes, 2)  # ≥2 so SupCon always has a positive pair
    actual_bs = per_class * n_classes
    n_batches = max(len(rows) // actual_bs, 1)

    # shuffle each class pool independently
    pools: dict[str, list[dict]] = {}
    for cls in classes:
        pool = list(by_class[cls])
        random.shuffle(pool)
        pools[cls] = pool

    batches: list[list[dict]] = []
    cursors: dict[str, int] = {cls: 0 for cls in classes}
    for _ in range(n_batches):
        batch: list[dict] = []
        for cls in classes:
            pool = pools[cls]
            for _ in range(per_class):
                if cursors[cls] >= len(pool):
                    random.shuffle(pool)
                    cursors[cls] = 0
                batch.append(pool[cursors[cls]])
                cursors[cls] += 1
        random.shuffle(batch)
        batches.append(batch)
    return batches


def _mean_loss(encoder, objective, rows, config, *, optimizer, partners=None) -> float:
    updating = optimizer is not None
    objective.train(updating)
    aug = getattr(config, "aug", None) if updating else None
    if not rows:
        return float("nan")
    if updating and getattr(config, "balanced", False):
        batches = _balanced_batches(rows, config.batch_size)
    elif updating:
        order = list(rows)
        random.shuffle(order)
        step = max(int(config.batch_size), 1)
        batches = [order[s:s + step] for s in range(0, len(order), step)]
    else:
        # validation: sequential, no oversampling
        step = max(int(config.batch_size), 1)
        batches = [rows[s:s + step] for s in range(0, len(rows), step)]
    total = 0.0
    seen = 0
    for batch in batches:
        images = [load_rgb(row["path"]) for row in batch]
        labels = [str(row["y16"]) for row in batch]
        paths = [row["path"] for row in batch]
        if aug:
            images, labels = expand_images(aug, images, labels, paths, partners)
        if updating:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(updating):
            online = embed(encoder, images, chunk=len(images))
            if aug:
                online, labels = expand_embeddings(aug, online, labels)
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
    parser.add_argument("--encoder", default="panderm", choices=["dinov2", "panderm", "biomedclip"])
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
    parser.add_argument("--balanced", action="store_true", help="class-balanced batch sampling")
    parser.add_argument("--top-k", type=int, default=None, help="keep only the top-K most prevalent diagnoses")
    parser.add_argument("--aug", default=None, choices=["mixup", "interp_pixel"])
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
        balanced=args.balanced,
        top_k=args.top_k,
        aug=args.aug,
    )


if __name__ == "__main__":
    train(_parse())
