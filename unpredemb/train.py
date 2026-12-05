"""Train a last-block LoRA so altered views of one image embed together.

    python -m unpredemb.train --encoder dinov2 --objective byol

The base encoder stays frozen. The checkpoint is the adapter only.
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

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from reasonedit.encoders import get_image_encoder
from reasonedit.encoders.images import load_rgb

from unpredemb.encoder import checkpoint_file, embed, vision_module
from unpredemb.lora import adapter_parameters, attach, save, set_target_mode, update_target
from unpredemb.objectives import canonical_objective, get_objective
from unpredemb.views import ViewConfig, make_views

N_TRAIN = 100
N_VAL = 50


@dataclass
class TrainConfig:
    encoder: str = "dinov2"
    objective: str = "byol"
    rank: int = 8
    lr: float = 1e-3
    epochs: int = 5
    ema_decay: float = 0.99
    seed: int = 42
    pool: str = "cls"
    device: str = "cpu"
    n_train: int = N_TRAIN
    n_val: int = N_VAL
    patience: int = 3
    checkpoint: Path | None = None
    overwrite: bool = False
    views: ViewConfig = ViewConfig()


def split_paths(n_train: int = N_TRAIN, n_val: int = N_VAL, seed: int = 42) -> tuple[list[Path], list[Path]]:
    """Fixed draw from the MIDAS dermoscopy images. The rest are for kNN eval."""
    frame = _dscope()
    need = int(n_train) + int(n_val)
    if need > len(frame):
        raise ValueError(f"Asked for {need} images, but only {len(frame)} dermoscopy images are on disk")
    pick = np.random.default_rng(seed).choice(len(frame), size=need, replace=False)
    chosen = frame.iloc[pick]
    train = [Path(path) for path in chosen["path"].iloc[: int(n_train)]]
    val = [Path(path) for path in chosen["path"].iloc[int(n_train):]]
    return train, val


def training_ids(n_train: int = N_TRAIN, n_val: int = N_VAL, seed: int = 42) -> set[str]:
    """Case ids used to train or validate. Both are excluded from kNN eval."""
    train, val = split_paths(n_train, n_val, seed)
    return {path.stem for path in (*train, *val)}


def train(config: TrainConfig) -> Path:
    _seed(config.seed)
    config.encoder = config.encoder.lower().strip()
    objective_name = canonical_objective(config.objective)
    device = _device(config.device)
    destination = Path(config.checkpoint) if config.checkpoint else checkpoint_file(config.encoder, objective_name)
    if destination.is_file() and not config.overwrite:
        print(f"[unpredemb] using cached adapter {destination}")
        return destination
    train_paths, val_paths = split_paths(config.n_train, config.n_val, config.seed)
    encoder = get_image_encoder(config.encoder, device=device, pool=config.pool)
    encoder._load()
    _freeze(encoder._model)
    adapters = attach(vision_module(encoder), config.rank)
    objective = get_objective(objective_name, encoder.dim).to(device)
    parameters = adapter_parameters(adapters)
    parameters += [param for param in objective.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config.lr, weight_decay=0.01)

    print(
        f"[unpredemb] {config.encoder} {objective_name}  "
        f"train={len(train_paths)} val={len(val_paths)} rank={config.rank} device={device}"
    )
    history = {"epoch": [], "train": [], "val": []}
    best_val = float("inf")
    wait = 0
    for epoch in range(config.epochs):
        train_loss = _mean_loss(
            encoder, adapters, objective, train_paths, config,
            optimizer=optimizer, ema_decay=config.ema_decay, epoch=epoch,
        )
        val_loss = _mean_loss(
            encoder, adapters, objective, val_paths, config,
            optimizer=None, ema_decay=config.ema_decay, epoch=epoch,
        )
        history["epoch"].append(epoch + 1)
        history["train"].append(train_loss)
        history["val"].append(val_loss)
        improved = val_loss < best_val
        _print_row(history, improved=improved)
        _save_history(destination, history)
        if improved:
            best_val = val_loss
            wait = 0
            save(destination, adapters, base=config.encoder, objective=objective_name, rank=config.rank)
        else:
            wait += 1
            if config.patience > 0 and wait >= config.patience:
                print(f"[unpredemb] early stop at epoch {epoch + 1} (patience={config.patience})", flush=True)
                break

    if wait == 0:
        save(destination, adapters, base=config.encoder, objective=objective_name, rank=config.rank)
    print(f"[unpredemb] saved {destination}")
    return destination


def _mean_loss(encoder, adapters, objective, paths, config, *, optimizer, ema_decay, epoch) -> float:
    """View-agreement loss. ``optimizer`` set means a training pass with an EMA update."""
    updating = optimizer is not None
    objective.train(updating)
    order = list(paths)
    if updating:
        random.shuffle(order)
    if not order:
        return float("nan")
    total = 0.0
    for step, path in enumerate(order, start=1):
        image = load_rgb(path)
        views = [image, *make_views(image, config.views)]
        if len(views) < 2:
            image.close()
            raise RuntimeError("Each image needs at least one altered view")
        if updating:
            optimizer.zero_grad(set_to_none=True)
            with torch.enable_grad():
                online = embed(encoder, views, chunk=len(views))
            set_target_mode(adapters, True)
            try:
                with torch.no_grad():
                    target = embed(encoder, views, chunk=len(views))
            finally:
                set_target_mode(adapters, False)
            loss = objective(online, target)
            loss.backward()
            optimizer.step()
            update_target(adapters, ema_decay)
            objective.update_target(ema_decay)
        else:
            set_target_mode(adapters, False)
            try:
                with torch.no_grad():
                    online = embed(encoder, views, chunk=len(views))
                    set_target_mode(adapters, True)
                    target = embed(encoder, views, chunk=len(views))
                    loss = objective(online, target)
            finally:
                set_target_mode(adapters, False)
        total += float(loss.detach())
        image.close()
        for view in views[1:]:
            view.close()
        if updating and epoch == 0 and step == 1:
            print(f"[unpredemb] {len(views)} views per image", flush=True)
    return total / len(order)


def _print_row(history: dict, *, improved: bool = False) -> None:
    if len(history["epoch"]) == 1:
        print(f"{'epoch':>5}  {'train':>8}  {'val':>8}", flush=True)
    epoch = history["epoch"][-1]
    train_loss = history["train"][-1]
    val_loss = history["val"][-1]
    mark = " *" if improved else ""
    print(f"{epoch:5d}  {train_loss:8.4f}  {val_loss:8.4f}{mark}", flush=True)


def _save_history(checkpoint: Path, history: dict) -> None:
    path = checkpoint.with_name(checkpoint.stem + "_history.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, indent=2))


def _dscope():
    viz = _REPO / "viz"
    if str(viz) not in sys.path:
        sys.path.insert(0, str(viz))
    from utils.cases import cases

    frame = cases("dscope")
    missing = [path for path in frame["path"] if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} dermoscopy images are missing, first: {missing[0]}")
    return frame


def _freeze(module) -> None:
    module.eval()
    for param in module.parameters():
        param.requires_grad_(False)


def _device(name: str | None) -> str:
    if not name:
        return "cuda" if torch.cuda.is_available() else "cpu"
    if str(name).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return str(name)


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _parse() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train an UnpredEmb LoRA")
    parser.add_argument("--encoder", default="dinov2", choices=["dinov2", "panderm", "biomedclip"])
    parser.add_argument("--objective", default="byol")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pool", default="cls", choices=["cls", "mean"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--n-train", type=int, default=N_TRAIN)
    parser.add_argument("--n-val", type=int, default=N_VAL)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-temperature", action="store_true")
    parser.add_argument("--no-blur", action="store_true")
    parser.add_argument("--no-brightness", action="store_true")
    parser.add_argument("--no-crops", action="store_true")
    args = parser.parse_args()
    views = ViewConfig(
        temperature=not args.no_temperature,
        blur=not args.no_blur,
        brightness=not args.no_brightness,
        crops=not args.no_crops,
    )
    return TrainConfig(
        encoder=args.encoder,
        objective=args.objective,
        rank=args.rank,
        lr=args.lr,
        epochs=args.epochs,
        ema_decay=args.ema_decay,
        seed=args.seed,
        pool=args.pool,
        device=_device(args.device),
        n_train=args.n_train,
        n_val=args.n_val,
        checkpoint=args.checkpoint,
        overwrite=args.overwrite,
        views=views,
    )


if __name__ == "__main__":
    train(_parse())
