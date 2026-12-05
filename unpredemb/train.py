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
from PIL import Image

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from reasonedit.encoders import get_image_encoder

from unpredemb.encoder import checkpoint_file, embed, vision_module
from unpredemb.lora import adapter_parameters, attach, save, set_target_mode, update_target
from unpredemb.objectives import canonical_objective, get_objective
from unpredemb.views import ViewConfig, make_views

DEFAULT_DATA = _REPO / "reasonedit" / "auto_scaler" / "data_dscope"


@dataclass
class TrainConfig:
    encoder: str = "dinov2"
    objective: str = "byol"
    rank: int = 8
    lr: float = 1e-3
    epochs: int = 5
    ema_decay: float = 0.99
    seed: int = 42
    chunk: int = 8
    pool: str = "cls"
    device: str = "cpu"
    data_dir: Path = DEFAULT_DATA
    checkpoint: Path | None = None
    views: ViewConfig = ViewConfig()


def training_ids(data_dir: Path = DEFAULT_DATA) -> set[str]:
    """Stems of the images used to fit the adapter, for exclusion at eval."""
    ids = set()
    for path in _image_paths(data_dir):
        ids.add(path.stem)
        ids.add(f"{path.stem}_dscope")
    return ids


def train(config: TrainConfig) -> Path:
    _seed(config.seed)
    config.encoder = config.encoder.lower().strip()
    objective_name = canonical_objective(config.objective)
    device = _device(config.device)
    paths = _image_paths(config.data_dir)
    encoder = get_image_encoder(config.encoder, device=device, pool=config.pool)
    encoder._load()
    _freeze(encoder._model)
    adapters = attach(vision_module(encoder), config.rank)
    objective = get_objective(objective_name, encoder.dim).to(device)
    parameters = adapter_parameters(adapters)
    parameters += [param for param in objective.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config.lr, weight_decay=0.01)
    destination = Path(config.checkpoint) if config.checkpoint else checkpoint_file(config.encoder, objective_name)

    print(
        f"[unpredemb] {config.encoder} {objective_name}  "
        f"images={len(paths)} rank={config.rank} device={device}"
    )
    for epoch in range(config.epochs):
        order = list(paths)
        random.shuffle(order)
        total = 0.0
        for step, path in enumerate(order, start=1):
            image = Image.open(path).convert("RGB")
            views = [image, *make_views(image, config.views)]
            if len(views) < 2:
                image.close()
                raise RuntimeError("Training needs the original image and at least one altered view")
            optimizer.zero_grad(set_to_none=True)
            with torch.enable_grad():
                online = embed(encoder, views, chunk=config.chunk)
            set_target_mode(adapters, True)
            try:
                with torch.no_grad():
                    target = embed(encoder, views, chunk=config.chunk)
            finally:
                set_target_mode(adapters, False)
            loss = objective(online, target)
            loss.backward()
            optimizer.step()
            update_target(adapters, config.ema_decay)
            objective.update_target(config.ema_decay)
            total += float(loss.detach())
            image.close()
            for view in views[1:]:
                view.close()
            if epoch == 0 and step == 1:
                print(f"[unpredemb] {len(views)} views per image")
            print(f"[unpredemb] epoch {epoch + 1} {step}/{len(order)} loss {float(loss.detach()):.4f}", flush=True)
        print(f"[unpredemb] epoch {epoch + 1} mean loss {total / len(order):.4f}", flush=True)

    save(destination, adapters, base=config.encoder, objective=objective_name, rank=config.rank)
    print(f"[unpredemb] saved {destination}")
    return destination


def _image_paths(data_dir: Path) -> list[Path]:
    data_dir = Path(data_dir)
    metadata = data_dir / "metadata.json"
    if metadata.is_file():
        rows = json.loads(metadata.read_text())
        paths = [data_dir / row["filename"] for row in rows]
    else:
        paths = sorted(data_dir.glob("*.jpg"))
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} training images are missing, first: {missing[0]}")
    if not paths:
        raise FileNotFoundError(f"No training images in {data_dir}")
    return paths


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
    parser.add_argument("--chunk", type=int, default=8)
    parser.add_argument("--pool", default="cls", choices=["cls", "mean"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--checkpoint", type=Path, default=None)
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
        chunk=args.chunk,
        pool=args.pool,
        device=_device(args.device),
        data_dir=args.data_dir,
        checkpoint=args.checkpoint,
        views=views,
    )


if __name__ == "__main__":
    train(_parse())
