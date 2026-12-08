"""kNN diagnosis consistency on train / val / test, then cache embeddings.

Encodes every dermoscopy image once. Evaluates kNN on each split separately
so overfitting is visible in the metric.

    python -m edit_encoder.learn_y.eval --encoder panderm --method last_block
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_VIZ = _REPO / "viz"
if str(_VIZ) not in sys.path:
    sys.path.insert(0, str(_VIZ))

from utils.cases import cases

from reasonedit.encoders.images import load_rgb

from edit_encoder.learn_y.encoder import LearnYEncoder, checkpoint_file, encoder_name
from edit_encoder.learn_y.train import filter_labels
from edit_encoder.shared.cache import save_embeddings
from edit_encoder.shared.eval import diagnosis_consistency
from edit_encoder.shared.split import get_split
from edit_encoder.unlearn.train import N_TRAIN, N_VAL, _device

_KS = (5, 10, 20)


def evaluate(
    encoder: str,
    *,
    method: str = "lora8",
    checkpoint: Path | None = None,
    seed: int = 42,
    n_train: int = N_TRAIN,
    n_val: int = N_VAL,
    batch_size: int = 32,
    ks: tuple[int, ...] = _KS,
    device: str | None = None,
    cache: bool = True,
    top_k: int | None = None,
) -> dict:
    encoder = encoder.lower().strip()
    method = method.lower().strip()
    device = _device(device)
    path = Path(checkpoint) if checkpoint else checkpoint_file(encoder, method=method)
    frame, _kept = filter_labels(cases("dscope"), top_k=top_k)
    frame = frame.sort_values("case_id").reset_index(drop=True)
    del n_train, n_val

    # encode all images once
    model = LearnYEncoder(base=encoder, objective=method, checkpoint=path, alpha=1.0, device=device)
    print(f"[learn_y] encoding {len(frame)} images")
    embeddings = _encode(model, frame["path"].tolist(), batch_size=batch_size)
    labels = frame["y16"].astype(str).to_numpy()

    # split masks
    split = get_split(seed)
    stems = frame["case_id"].astype(str)
    paths_col = frame["path"].map(lambda item: Path(item).stem)
    masks = {}
    for part in ("train", "val", "test"):
        ids = set(split[part])
        masks[part] = (stems.isin(ids) | paths_col.isin(ids)).to_numpy()

    # kNN on each split
    after = {}
    for part in ("train", "val", "test"):
        keep = masks[part]
        if keep.sum() > 0:
            after[part] = diagnosis_consistency(embeddings[keep], labels[keep], ks)

    # original encoder on test for before/after comparison
    before = _before(encoder, frame, masks["test"], labels, batch_size, ks, device)

    report = {
        "encoder": encoder,
        "name": encoder_name(encoder, method),
        "checkpoint": str(path),
        "seed": int(seed),
        "after": after,
    }
    if before is not None:
        report["before"] = before

    _print(report, ks)

    if cache:
        folder = save_embeddings(
            "learn_y",
            encoder_name(encoder, method),
            "dscope",
            embeddings,
            frame["case_id"].astype(str).tolist(),
            meta={"base": encoder, "checkpoint": str(path)},
        )
        report["cache"] = str(folder)
        print(f"[learn_y] cached {folder}")

    out = path.parent / "knn.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"[learn_y] saved {out}")
    return report


def _before(encoder, frame, keep, labels, batch_size, ks, device):
    from reasonedit.encoders import get_image_encoder

    model = get_image_encoder(encoder, device=device)
    print(f"[learn_y] encoding test with the original {encoder}")
    paths = frame["path"].to_numpy()[keep].tolist()
    embeddings = _encode(model, paths, batch_size=batch_size)
    return diagnosis_consistency(embeddings, labels[keep], ks)


def _encode(model, paths: list[str], batch_size: int):
    rows = []
    step = max(int(batch_size), 1)
    for start in range(0, len(paths), step):
        images = [load_rgb(path) for path in paths[start:start + step]]
        rows.append(model.encode(images).detach().cpu().numpy().astype(np.float32))
        for image in images:
            image.close()
        done = min(start + step, len(paths))
        print(f"[learn_y] {done}/{len(paths)}", flush=True)
    return np.concatenate(rows, axis=0)


def _print(report: dict, ks: tuple[int, ...]) -> None:
    name = report["name"]
    after = report["after"]
    before = report.get("before")
    print(f"\n[learn_y] {name}")
    parts = [p for p in ("train", "val", "test") if p in after]
    header = f"{'k':>6}"
    if before:
        header += f"  {'orig':>8}"
    for part in parts:
        header += f"  {part:>8}"
    print(header)
    for k in ks:
        row = f"{k:>6}"
        if before:
            row += f"  {before[str(k)]['macro']:8.3f}"
        for part in parts:
            row += f"  {after[part][str(k)]['macro']:8.3f}"
        print(row)


def _parse():
    parser = argparse.ArgumentParser(description="kNN diagnosis consistency for learn_y")
    parser.add_argument("--encoder", default="panderm", choices=["dinov2", "panderm", "biomedclip"])
    parser.add_argument("--method", default="last_block")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-train", type=int, default=N_TRAIN)
    parser.add_argument("--n-val", type=int, default=N_VAL)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ks", default="5,10,20")
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--top-k", type=int, default=None, help="keep only the top-K most prevalent diagnoses")
    args = parser.parse_args()
    ks = tuple(int(part) for part in args.ks.split(",") if part.strip())
    return evaluate(
        args.encoder,
        method=args.method,
        checkpoint=args.checkpoint,
        seed=args.seed,
        n_train=args.n_train,
        n_val=args.n_val,
        batch_size=args.batch_size,
        ks=ks,
        device=args.device,
        cache=not args.no_cache,
        top_k=args.top_k,
    )


if __name__ == "__main__":
    _parse()
