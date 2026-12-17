"""Train a last-block LoRA so altered views of one image embed together.

    python -m edit_encoder.edit.unlearn.train --encoder dinov2 --objective byol

The base encoder stays frozen. The checkpoint is the adapter only.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from edit_vlm.reasonedit.encoders import get_image_encoder
from data_norm.image_norm import load_rgb

from edit_encoder.edit.unlearn.encoder import checkpoint_file, embed, vision_module
from edit_encoder.edit.shared.lora import adapter_parameters, attach, save, set_target_mode, update_target
from edit_encoder.edit.unlearn.objectives import canonical_objective, get_objective
from edit_encoder.edit.unlearn.views import ViewConfig, make_views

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
    batch_size: int = 8
    checkpoint: Path | None = None
    overwrite: bool = False
    views: ViewConfig = ViewConfig()


def split_paths(n_train: int = N_TRAIN, n_val: int = N_VAL, seed: int = 42) -> tuple[list[Path], list[Path]]:
    """Train and val paths from the shared y16 60/20/20 split.

    ``n_train`` and ``n_val`` are accepted so older commands still run.
    They do not change the split.
    """
    del n_train, n_val
    from edit_encoder.edit.shared.split import get_split

    split = get_split(seed)
    frame = _dscope()
    by_id = {}
    for path, case_id in zip(frame["path"], frame["case_id"].astype(str)):
        by_id[str(case_id)] = Path(path)
        by_id[Path(path).stem] = Path(path)
    return _take(split["train"], by_id), _take(split["val"], by_id)


def test_ids(seed: int = 42) -> set[str]:
    """Case ids in the shared test split. This is the kNN eval set."""
    from edit_encoder.edit.shared.split import get_split

    return set(get_split(seed)["test"])


def training_ids(n_train: int = N_TRAIN, n_val: int = N_VAL, seed: int = 42) -> set[str]:
    """Case ids used to train or validate. Both are excluded from kNN eval."""
    del n_train, n_val
    from edit_encoder.edit.shared.split import get_split

    split = get_split(seed)
    return set(split["train"]) | set(split["val"])


def _take(ids: list[str], by_id: dict[str, Path]) -> list[Path]:
    missing = [case_id for case_id in ids if case_id not in by_id]
    if missing:
        raise FileNotFoundError(f"{len(missing)} split ids are not on disk, first: {missing[0]}")
    return [by_id[case_id] for case_id in ids]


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
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(config.epochs, 1), eta_min=config.lr * 0.01,
    )

    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    print(
        f"[unpredemb] {config.encoder} {objective_name}  "
        f"train={len(train_paths)} val={len(val_paths)} "
        f"batch={max(int(config.batch_size), 1)} rank={config.rank} device={device}"
    )
    history = {"epoch": [], "train": [], "val": [], "lr": []}
    best_val = float("inf")
    wait = 0
    for epoch in range(config.epochs):
        lr = optimizer.param_groups[0]["lr"]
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
        history["lr"].append(lr)
        improved = val_loss < best_val
        _print_row(history, improved=improved)
        _save_history(destination, history)
        scheduler.step()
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
    """View-agreement loss. ``optimizer`` set means a training pass with an EMA update.

    Several images share one forward. The loss is still the mean of the
    per-image view losses, so views of different images are not matched.
    The next batch of views is built while the current batch is on the GPU.
    """
    updating = optimizer is not None
    objective.train(updating)
    order = list(paths)
    if updating:
        random.shuffle(order)
    if not order:
        return float("nan")
    batches = list(_chunks(order, max(int(config.batch_size), 1)))
    total = 0.0
    seen = 0
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(_view_groups, batches[0], config)
        for step, _batch in enumerate(batches, start=1):
            groups = pending.result()
            if step < len(batches):
                pending = pool.submit(_view_groups, batches[step], config)
            if updating:
                optimizer.zero_grad(set_to_none=True)
            loss = _batch_loss(encoder, adapters, objective, groups, updating=updating)
            if updating:
                loss.backward()
                optimizer.step()
                decay = ema_decay ** len(groups)
                update_target(adapters, decay)
                objective.update_target(decay)
            total += float(loss.detach()) * len(groups)
            seen += len(groups)
            _close_groups(groups)
            if updating and epoch == 0 and step == 1:
                print(
                    f"[unpredemb] batch {len(groups)} images, {len(groups[0])} views each",
                    flush=True,
                )
    return total / seen


def _chunks(items: list, size: int):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _view_groups(paths: list[Path], config: TrainConfig) -> list[list]:
    groups = []
    for path in paths:
        image = load_rgb(path)
        views = [image, *make_views(image, config.views)]
        if len(views) < 2:
            image.close()
            raise RuntimeError("Each image needs at least one altered view")
        groups.append(views)
    return groups


def _close_groups(groups: list[list]) -> None:
    for views in groups:
        for view in views:
            view.close()


def _batch_loss(encoder, adapters, objective, groups, *, updating: bool) -> torch.Tensor:
    """One forward over every view in the batch, then a loss per image."""
    flat = [view for group in groups for view in group]
    if updating:
        with torch.enable_grad():
            online = embed(encoder, flat, chunk=len(flat))
        set_target_mode(adapters, True)
        try:
            with torch.no_grad():
                target = embed(encoder, flat, chunk=len(flat))
        finally:
            set_target_mode(adapters, False)
    else:
        set_target_mode(adapters, False)
        try:
            with torch.no_grad():
                online = embed(encoder, flat, chunk=len(flat))
                set_target_mode(adapters, True)
                target = embed(encoder, flat, chunk=len(flat))
        finally:
            set_target_mode(adapters, False)
    losses = []
    start = 0
    for group in groups:
        count = len(group)
        losses.append(objective(online[start:start + count], target[start:start + count]))
        start += count
    return torch.stack(losses).mean()


def _print_row(history: dict, *, improved: bool = False) -> None:
    if len(history["epoch"]) == 1:
        print(f"{'epoch':>5}  {'lr':>8}  {'train':>8}  {'val':>8}", flush=True)
    epoch = history["epoch"][-1]
    lr = history["lr"][-1]
    train_loss = history["train"][-1]
    val_loss = history["val"][-1]
    mark = " *" if improved else ""
    print(f"{epoch:5d}  {lr:8.1e}  {train_loss:8.4f}  {val_loss:8.4f}{mark}", flush=True)


def _save_history(checkpoint: Path, history: dict) -> None:
    path = checkpoint.with_name(checkpoint.stem + "_history.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, indent=2))


def _dscope():
    viz = _REPO / "run" / "viz_encoder"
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
    parser.add_argument("--batch-size", type=int, default=8, help="Images per training step")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--n-views", type=int, default=25)
    parser.add_argument("--crop-prob", type=float, default=0.7)
    parser.add_argument("--hair-prob", type=float, default=0.4)
    parser.add_argument("--marker-prob", type=float, default=0.3)
    parser.add_argument("--no-crops", action="store_true")
    args = parser.parse_args()
    views = ViewConfig(
        n=args.n_views,
        crop=not args.no_crops,
        crop_prob=args.crop_prob,
        hair_prob=args.hair_prob,
        marker_prob=args.marker_prob,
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
        batch_size=args.batch_size,
        checkpoint=args.checkpoint,
        overwrite=args.overwrite,
        views=views,
    )


if __name__ == "__main__":
    train(_parse())
