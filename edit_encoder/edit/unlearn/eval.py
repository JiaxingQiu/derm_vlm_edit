"""kNN diagnosis consistency before and after the adapter.

``alpha = 0`` is the original encoder. ``alpha = 1`` is the tuned one.
The same images are scored both times. Training and validation images are left out.
Default is every remaining dermoscopy image; ``--subsample N`` draws a
fixed-seed, diagnosis-stratified subset.

    python -m edit_encoder.edit.unlearn.eval --encoder dinov2 --objective byol
    python -m edit_encoder.edit.unlearn.eval --encoder dinov2 --objective byol --subsample 200
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_VIZ = _REPO / "run" / "viz_encoder"
if str(_VIZ) not in sys.path:
    sys.path.insert(0, str(_VIZ))

from utils.cases import cases

from data_norm.image_norm import load_rgb

from edit_encoder.eval.retrieval import print_table, retrieval_metrics
from edit_encoder.edit.unlearn.encoder import UnpredEmbEncoder, checkpoint_file
from edit_encoder.edit.unlearn.objectives import canonical_objective
from edit_encoder.edit.unlearn.train import N_TRAIN, N_VAL, _device, test_ids

RESULTS = Path(__file__).resolve().parent / "results"
_KS = (1, 5, 10)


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
    orig_metrics = retrieval_metrics(before, labels, ks)
    after_metrics = retrieval_metrics(after, labels, ks)
    report = {
        "encoder": encoder,
        "objective": objective,
        "checkpoint": str(path),
        "n": int(len(frame)),
        "n_diagnoses": int(len(set(labels))),
        "subsample": int(subsample),
        "seed": int(seed),
        "orig": orig_metrics,
        "after": {"test": after_metrics},
    }
    print_table(f"unpredemb {encoder} {objective}", "test y16", {"orig": orig_metrics, "test": after_metrics}, ks)
    _print_coarser(encoder, objective, frame, before, after, ks)
    destination = Path(out) if out else RESULTS / f"{encoder}_{objective}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2))
    print(f"[unpredemb] saved {destination}")
    return report





def _print_coarser(encoder, objective, frame, before, after, ks) -> None:
    """Print y_mid and y3 retrieval without changing the saved y16 report."""
    import numpy as np

    for col in ("y_mid", "y3"):
        if col not in frame.columns:
            continue
        labels = frame[col].astype(str).to_numpy()
        keep = np.array([label.lower() != "unknown" for label in labels])
        if int(keep.sum()) < 2:
            continue
        orig = retrieval_metrics(before[keep], labels[keep], ks)
        edited = retrieval_metrics(after[keep], labels[keep], ks)
        print_table(
            f"unpredemb {encoder} {objective}",
            f"test {col}",
            {"orig": orig, "test": edited},
            ks,
        )


def _queries(subsample: int, seed: int, n_train: int, n_val: int):
    del n_train, n_val
    frame = cases("dscope")
    held_out = test_ids(seed)
    stems = frame["case_id"].astype(str)
    paths = frame["path"].map(lambda path: Path(path).stem)
    frame = frame.loc[stems.isin(held_out) | paths.isin(held_out)].copy()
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
