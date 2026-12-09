"""kNN diagnosis consistency on train / val / test, then cache embeddings.

Encodes every dermoscopy image. ``top_k`` does not drop images here: the
first table scores only the diagnoses used in training, and the second
scores every known diagnosis. The cached file covers the full image table.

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
    frame = cases("dscope").sort_values("case_id").reset_index(drop=True)
    del n_train, n_val
    labels = frame["y16"].astype(str).to_numpy()
    known = np.array([label.lower() != "unknown" for label in labels])
    topk_names = _topk_names(frame.loc[known], top_k)
    in_topk = np.isin(labels, topk_names) if topk_names is not None else known

    model = LearnYEncoder(base=encoder, objective=method, checkpoint=path, alpha=1.0, device=device)
    print(f"[learn_y] encoding {len(frame)} images")
    embeddings = _encode(model, frame["path"].tolist(), batch_size=batch_size)

    split = get_split(seed)
    stems = frame["case_id"].astype(str)
    paths_col = frame["path"].map(lambda item: Path(item).stem)
    in_split = {}
    for part in ("train", "val", "test"):
        ids = set(split[part])
        in_split[part] = (stems.isin(ids) | paths_col.isin(ids)).to_numpy()

    all_masks = {part: in_split[part] & known for part in in_split}
    top_masks = {part: in_split[part] & in_topk for part in in_split}
    all_after = _score(embeddings, labels, all_masks, ks)
    top_after = _score(embeddings, labels, top_masks, ks) if topk_names is not None else None

    orig = _encode_rows(encoder, frame, all_masks["test"], batch_size, device)
    all_before = diagnosis_consistency(orig, labels[all_masks["test"]], ks)
    top_before = None
    if topk_names is not None:
        among = in_topk[all_masks["test"]]
        if int(among.sum()) > 1:
            top_before = diagnosis_consistency(orig[among], labels[all_masks["test"]][among], ks)

    focused_after = top_after if top_after is not None else all_after
    focused_before = top_before if top_before is not None else all_before
    report = {
        "encoder": encoder,
        "name": encoder_name(encoder, method),
        "checkpoint": str(path),
        "seed": int(seed),
        "top_k": None if top_k is None else int(top_k),
        "before": focused_before,
        "after": focused_after,
        "all_before": all_before,
        "all_after": all_after,
    }
    if top_before is not None:
        report["topk_before"] = top_before
        report["topk_after"] = top_after

    if topk_names is not None:
        _print(report["name"], f"top {len(topk_names)}", top_after, top_before, ks)
    _print(report["name"], "all", all_after, all_before, ks)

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


def _topk_names(known, top_k: int | None):
    """Diagnosis names the trainer kept, or None when every known diagnosis is used."""
    if top_k is None:
        return None
    counts = known["y16"].astype(str).value_counts()
    return counts.index[: int(top_k)].astype(str).tolist()


def _score(embeddings, labels, masks, ks) -> dict:
    scored = {}
    for part, keep in masks.items():
        if int(keep.sum()) > 1:
            scored[part] = diagnosis_consistency(embeddings[keep], labels[keep], ks)
    return scored


def _encode_rows(encoder, frame, keep, batch_size, device):
    from reasonedit.encoders import get_image_encoder

    model = get_image_encoder(encoder, device=device)
    print(f"[learn_y] encoding test with the original {encoder}")
    paths = frame["path"].to_numpy()[keep].tolist()
    return _encode(model, paths, batch_size=batch_size)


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


def _print(name: str, scope: str, after: dict, before, ks: tuple[int, ...]) -> None:
    print(f"\n[learn_y] {name}  {scope}")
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
    parser.add_argument("--top-k", type=int, default=None, help="first kNN table uses the top-K training diagnoses; embeddings cover every image")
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
