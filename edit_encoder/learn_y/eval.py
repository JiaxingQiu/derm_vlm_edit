"""kNN diagnosis consistency of a diagnosis-supervised LoRA, then cache embeddings.

The metric uses the same held-out dermoscopy images as unlearn. The cache
stores every dermoscopy image so the viz can draw the full geometry.

    python -m edit_encoder.learn_y.eval --encoder panderm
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
from edit_encoder.shared.cache import save_embeddings
from edit_encoder.shared.eval import diagnosis_consistency
from edit_encoder.shared.split import get_split
from edit_encoder.unlearn.train import N_TRAIN, N_VAL, _device

_KS = (5, 10, 20)


def evaluate(
    encoder: str,
    *,
    checkpoint: Path | None = None,
    seed: int = 42,
    n_train: int = N_TRAIN,
    n_val: int = N_VAL,
    batch_size: int = 32,
    ks: tuple[int, ...] = _KS,
    device: str | None = None,
    cache: bool = True,
) -> dict:
    encoder = encoder.lower().strip()
    device = _device(device)
    path = Path(checkpoint) if checkpoint else checkpoint_file(encoder)
    frame = cases("dscope").sort_values("case_id").reset_index(drop=True)
    model = LearnYEncoder(base=encoder, checkpoint=path, alpha=1.0, device=device)
    print(f"[learn_y] encoding {len(frame)} images")
    embeddings = _encode(model, frame["path"].tolist(), batch_size=batch_size)
    labels = frame["y16"].astype(str).to_numpy()
    del n_train, n_val
    test = set(get_split(seed)["test"])
    stems = frame["case_id"].astype(str)
    paths = frame["path"].map(lambda item: Path(item).stem)
    keep = (stems.isin(test) | paths.isin(test)).to_numpy()
    report = {
        "encoder": encoder,
        "name": encoder_name(encoder),
        "checkpoint": str(path),
        "n": int(keep.sum()),
        "n_diagnoses": int(len(set(labels[keep].tolist()))),
        "seed": int(seed),
        "after": diagnosis_consistency(embeddings[keep], labels[keep], ks),
    }
    before = _before(encoder, frame, keep, labels, batch_size, ks, device)
    if before is not None:
        report["before"] = before
    _print(report, ks)
    if cache:
        folder = save_embeddings(
            "learn_y",
            encoder_name(encoder),
            "dscope",
            embeddings,
            frame["case_id"].astype(str).tolist(),
            meta={"base": encoder, "objective": "infonce", "checkpoint": str(path)},
        )
        report["cache"] = str(folder)
        print(f"[learn_y] cached {folder}")
    out = path.parent / "knn.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"[learn_y] saved {out}")
    return report


def _before(encoder, frame, keep, labels, batch_size, ks, device):
    """Original encoder on the same holdout."""
    from reasonedit.encoders import get_image_encoder

    model = get_image_encoder(encoder, device=device)
    print(f"[learn_y] encoding holdout with the original {encoder}")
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
    print(f"[learn_y] {report['name']}  n={report['n']}  diagnoses={report['n_diagnoses']}")
    has_before = "before" in report
    header = f"{'k':>6}  {'before':>8}  {'after':>8}" if has_before else f"{'k':>6}  {'after':>8}"
    print(header)
    for k in ks:
        after = report["after"][str(k)]["macro"]
        if has_before:
            before = report["before"][str(k)]["macro"]
            print(f"{k:>6}  {before:8.3f}  {after:8.3f}")
        else:
            print(f"{k:>6}  {after:8.3f}")


def _parse():
    parser = argparse.ArgumentParser(description="kNN diagnosis consistency for learn_y")
    parser.add_argument("--encoder", default="panderm", choices=["dinov2", "panderm", "biomedclip"])
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-train", type=int, default=N_TRAIN)
    parser.add_argument("--n-val", type=int, default=N_VAL)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ks", default="5,10,20")
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()
    ks = tuple(int(part) for part in args.ks.split(",") if part.strip())
    return evaluate(
        args.encoder,
        checkpoint=args.checkpoint,
        seed=args.seed,
        n_train=args.n_train,
        n_val=args.n_val,
        batch_size=args.batch_size,
        ks=ks,
        device=args.device,
        cache=not args.no_cache,
    )


if __name__ == "__main__":
    _parse()
