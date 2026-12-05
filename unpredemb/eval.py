"""kNN diagnosis consistency before and after the adapter.

``alpha = 0`` is the original encoder. ``alpha = 1`` is the tuned one.
The same images are scored both times. Training and validation images are left out.
Default is every remaining dermoscopy image; ``--subsample N`` draws a
fixed-seed, diagnosis-stratified subset.

    python -m unpredemb.eval --encoder dinov2 --objective byol
    python -m unpredemb.eval --encoder dinov2 --objective byol --subsample 200
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_VIZ = _REPO / "viz"
if str(_VIZ) not in sys.path:
    sys.path.insert(0, str(_VIZ))

from utils.cases import cases

from reasonedit.encoders.images import load_rgb

from unpredemb.encoder import UnpredEmbEncoder, checkpoint_file
from unpredemb.objectives import canonical_objective
from unpredemb.train import N_TRAIN, N_VAL, _device, training_ids

RESULTS = Path(__file__).resolve().parent / "results"
_KS = (5, 10, 20)


def evaluate(
    encoder: str,
    objective: str,
    *,
    checkpoint: Path | None = None,
    subsample: int = 0,
    seed: int = 42,
    n_train: int = N_TRAIN,
    n_val: int = N_VAL,
    batch_size: int = 50,
    ks: tuple[int, ...] = _KS,
    device: str | None = None,
    out: Path | None = None,
) -> dict:
    objective = canonical_objective(objective)
    device = _device(device)
    path = Path(checkpoint) if checkpoint else checkpoint_file(encoder, objective)
    frame = _queries(subsample=subsample, seed=seed, n_train=n_train, n_val=n_val)
    labels = frame["y16"].astype(str).to_numpy()
    model = UnpredEmbEncoder(
        base=encoder,
        objective=objective,
        checkpoint=path,
        alpha=0.0,
        device=device,
    )
    print(f"[unpredemb] encoding {len(frame)} images, alpha 0")
    before = _encode(model, frame["path"].tolist(), batch_size=batch_size)
    model.set_alpha(1.0)
    print(f"[unpredemb] encoding {len(frame)} images, alpha 1")
    after = _encode(model, frame["path"].tolist(), batch_size=batch_size)
    report = {
        "encoder": encoder,
        "objective": objective,
        "checkpoint": str(path),
        "n": int(len(frame)),
        "n_diagnoses": int(len(set(labels))),
        "subsample": int(subsample),
        "seed": int(seed),
        "before": diagnosis_consistency(before, labels, ks),
        "after": diagnosis_consistency(after, labels, ks),
    }
    _print(report, ks)
    destination = Path(out) if out else RESULTS / f"{encoder}_{objective}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2))
    print(f"[unpredemb] saved {destination}")
    return report


def diagnosis_consistency(
    embeddings: np.ndarray,
    labels: np.ndarray,
    ks: tuple[int, ...] = _KS,
) -> dict:
    """Macro-averaged share of L2 neighbors with the query's diagnosis.

    The query itself is not a neighbor. Each diagnosis contributes equally.
    """
    if len(embeddings) != len(labels):
        raise ValueError("embeddings and labels must have the same length")
    if len(labels) < 2:
        raise ValueError("need at least two images")
    distances = _l2(embeddings)
    np.fill_diagonal(distances, np.inf)
    diagnoses = sorted(set(labels.tolist()))
    scores = {}
    farthest = len(labels) - 1
    for k in ks:
        take = min(int(k), farthest)
        purity = np.empty(len(labels), dtype=np.float64)
        for i in range(len(labels)):
            neighbors = np.argpartition(distances[i], take - 1)[:take]
            purity[i] = np.mean(labels[neighbors] == labels[i])
        per_class = {
            diagnosis: float(purity[labels == diagnosis].mean())
            for diagnosis in diagnoses
        }
        scores[str(k)] = {
            "macro": float(np.mean(list(per_class.values()))),
            "per_class": per_class,
        }
    return scores


def _queries(subsample: int, seed: int, n_train: int, n_val: int):
    frame = cases("dscope")
    held_out = training_ids(n_train, n_val, seed)
    stems = frame["case_id"].astype(str)
    paths = frame["path"].map(lambda path: Path(path).stem)
    frame = frame.loc[~stems.isin(held_out) & ~paths.isin(held_out)].copy()
    unknown = frame["y16"].astype(str) == "unknown"
    if unknown.any():
        print(f"[unpredemb] dropping {int(unknown.sum())} images with unknown diagnosis")
        frame = frame.loc[~unknown].copy()
    frame = _subsample(frame, subsample, seed)
    frame = frame.sort_values("case_id").reset_index(drop=True)
    print(f"[unpredemb] {len(frame)} eval images, {frame['y16'].nunique()} diagnoses")
    return frame


def _subsample(frame, n: int, seed: int):
    if n <= 0 or n >= len(frame):
        return frame
    rng = np.random.default_rng(seed)
    picked = []
    for _, group in frame.groupby("y16"):
        k = max(1, int(round(n * len(group) / len(frame))))
        k = min(k, len(group))
        choice = rng.choice(len(group), size=k, replace=False)
        picked.append(group.iloc[choice])
    out = pd.concat(picked)
    if len(out) > n:
        out = out.sample(n=n, random_state=seed)
    return out


def _encode(model: UnpredEmbEncoder, paths: list[str], batch_size: int) -> np.ndarray:
    rows = []
    step = max(int(batch_size), 1)
    for start in range(0, len(paths), step):
        images = [load_rgb(path) for path in paths[start:start + step]]
        rows.append(model.encode(images).detach().cpu().numpy().astype(np.float32))
        for image in images:
            image.close()
        done = min(start + step, len(paths))
        print(f"[unpredemb] {done}/{len(paths)}", flush=True)
    return np.concatenate(rows, axis=0)


def _l2(embeddings: np.ndarray) -> np.ndarray:
    x = np.asarray(embeddings, dtype=np.float32)
    square = np.sum(x * x, axis=1, keepdims=True)
    dist = square + square.T - 2 * (x @ x.T)
    np.maximum(dist, 0, out=dist)
    return np.sqrt(dist)


def _print(report: dict, ks: tuple[int, ...]) -> None:
    print(
        f"[unpredemb] {report['encoder']} {report['objective']}  "
        f"n={report['n']}  diagnoses={report['n_diagnoses']}"
    )
    print(f"{'k':>6}  {'before':>8}  {'after':>8}")
    for k in ks:
        before = report["before"][str(k)]["macro"]
        after = report["after"][str(k)]["macro"]
        print(f"{k:>6}  {before:8.3f}  {after:8.3f}")


def _parse():
    parser = argparse.ArgumentParser(description="Before/after kNN diagnosis consistency")
    parser.add_argument("--encoder", default="dinov2", choices=["dinov2", "panderm", "biomedclip"])
    parser.add_argument("--objective", default="byol")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--subsample", type=int, default=0, help="0 uses every eval image")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-train", type=int, default=N_TRAIN)
    parser.add_argument("--n-val", type=int, default=N_VAL)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--ks", default="5,10,20")
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    ks = tuple(int(part) for part in args.ks.split(",") if part.strip())
    return evaluate(
        args.encoder,
        args.objective,
        checkpoint=args.checkpoint,
        subsample=args.subsample,
        seed=args.seed,
        n_train=args.n_train,
        n_val=args.n_val,
        batch_size=args.batch_size,
        ks=ks,
        device=args.device,
        out=args.out,
    )


if __name__ == "__main__":
    _parse()
