"""Finetune every weight in the last transformer block with diagnosis InfoNCE.

    python -m edit_encoder.edit.learn_y.train_block --encoder panderm

The earlier blocks stay frozen. The block input is detached, so the backward
pass stores only this block. The checkpoint is the block's state dict.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_VIZ = _REPO / "run" / "viz"
if str(_VIZ) not in sys.path:
    sys.path.insert(0, str(_VIZ))

from utils.cases import cases

from edit_vlm.reasonedit.encoders import get_image_encoder

from edit_encoder.edit.learn_y.augment import balance_summary, normalize, setup
from edit_encoder.edit.learn_y.encoder import checkpoint_file
from edit_encoder.edit.learn_y.objectives import make_objective
from edit_encoder.edit.learn_y.train import (
    _freeze,
    _mean_loss,
    _print_row,
    _rows,
    _save_history,
    filter_labels,
)
from edit_encoder.edit.shared.lora import _detach_input, _last_blocks
from edit_encoder.edit.shared.split import describe, get_split
from edit_encoder.edit.unlearn.encoder import vision_module
from edit_encoder.edit.unlearn.train import _device, _seed


@dataclass
class BlockConfig:
    encoder: str = "panderm"
    loss: str = "supcon"
    lr: float = 1e-4
    epochs: int = 20
    temperature: float = 0.07
    seed: int = 42
    pool: str = "cls"
    device: str = "cpu"
    patience: int = 3
    batch_size: int = 32
    checkpoint: Path | None = None
    overwrite: bool = False
    top_k: int | None = None
    aug: str | None = None
    label_col: str = "y16"


def train_block(config: BlockConfig) -> Path:
    from edit_encoder.edit.learn_y.data import label_column

    _seed(config.seed)
    config.encoder = config.encoder.lower().strip()
    config.label_col = label_column(config.label_col)
    device = _device(config.device)
    config.aug = normalize(config.aug)
    dest = (
        Path(config.checkpoint)
        if config.checkpoint
        else checkpoint_file(
            config.encoder, method="last_block", top_k=config.top_k, loss=config.loss, aug=config.aug,
            label_col=config.label_col,
        )
    )
    if dest.is_file() and not config.overwrite:
        print(f"[learn_y/last_block] using cached checkpoint {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)

    full = cases("dscope")
    frame, labels = filter_labels(full, top_k=config.top_k, label_col=config.label_col)
    split = get_split(config.seed)
    print(
        f"[learn_y/last_block] shared split · {config.label_col}\n"
        + describe(split, full, config.label_col),
        flush=True,
    )
    train_rows, val_rows = _rows(frame, split["train"]), _rows(frame, split["val"])
    if len(train_rows) < 2:
        raise RuntimeError(f"Only {len(train_rows)} labelled training images")

    encoder = get_image_encoder(config.encoder, device=device, pool=config.pool)
    encoder._load()
    _freeze(encoder._model)
    block = _open_last_block(encoder)
    n_params = sum(p.numel() for p in block.parameters() if p.requires_grad)
    objective = make_objective(config.loss, encoder.dim, labels, config.temperature).to(device)
    trainable = list(block.parameters()) + list(objective.parameters())
    optimizer = torch.optim.AdamW(
        [p for p in trainable if p.requires_grad] or list(block.parameters()),
        lr=config.lr,
        weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(config.epochs, 1), eta_min=config.lr * 0.01,
    )
    print(
        f"[learn_y/last_block] {config.encoder}  label={config.label_col}  params={n_params:,}  "
        f"diagnoses={len(labels)}  train={len(train_rows)} val={len(val_rows)} "
        f"batch={config.batch_size} device={device}"
        + (f" aug={config.aug}" if config.aug else "")
    )
    plan = None
    if config.aug:
        plan = setup(config.aug, train_rows, config.label_col)
        if plan.aug == "mixup":
            plan.load_bank(encoder, train_rows, max(int(config.batch_size), 1))
        print(balance_summary(train_rows, config.label_col), flush=True)
    history: dict[str, list] = {"epoch": [], "train": [], "val": [], "lr": []}
    best_val = float("inf")
    wait = 0
    for epoch in range(config.epochs):
        if plan is not None and plan.aug == "mixup_adapt":
            plan.load_bank(encoder, train_rows, max(int(config.batch_size), 1))
        lr = optimizer.param_groups[0]["lr"]
        block.train()
        train_loss = _mean_loss(encoder, objective, train_rows, config, optimizer=optimizer, plan=plan)
        block.eval()
        val_loss = _mean_loss(encoder, objective, val_rows, config, optimizer=None)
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
            _save_block(dest, block, config.encoder, loss=config.loss)
        else:
            wait += 1
            if config.patience > 0 and wait >= config.patience:
                print(f"[learn_y/last_block] early stop at epoch {epoch + 1}", flush=True)
                break
    if wait == 0:
        _save_block(dest, block, config.encoder, loss=config.loss)
    print(f"[learn_y/last_block] saved {dest}")
    return dest


def _open_last_block(encoder):
    _, blocks = _last_blocks(vision_module(encoder))
    block = blocks[-1]
    for param in block.parameters():
        param.requires_grad_(True)
    block.register_forward_pre_hook(_detach_input)
    return block


def _save_block(path: Path, block, base: str, loss: str = "supcon") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "type": "last_block",
            "base": base,
            "objective": loss,
            "block": {key: value.detach().cpu() for key, value in block.state_dict().items()},
        },
        path,
    )


def _parse() -> BlockConfig:
    parser = argparse.ArgumentParser(description="Finetune the last transformer block")
    parser.add_argument("--encoder", default="panderm", choices=["dinov2", "panderm", "biomedclip", "monet", "dermfm", "dermfm-aligned"])
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pool", default="cls", choices=["cls", "mean"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--top-k", type=int, default=None, help="keep only the top-K most prevalent diagnoses")
    parser.add_argument("--aug", default=None, choices=["mixup", "mixup_adapt", "interp_pixel"])
    parser.add_argument("--label-col", default="y16", help="y16, y_mid, or y3")
    args = parser.parse_args()
    return BlockConfig(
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
        aug=args.aug,
        label_col=args.label_col,
    )


if __name__ == "__main__":
    train_block(_parse())
