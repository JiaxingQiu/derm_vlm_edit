"""kNN diagnosis consistency on train / val / test, then cache embeddings.

Encodes every dermoscopy image. ``top_k`` does not drop images here: the
first table scores only the diagnoses used in training, and the second
scores every known diagnosis. The cached file covers the full image table.

    python -m edit_encoder.edit.learn_y.eval --encoder panderm --method last_block
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_VIZ = _REPO / "run" / "viz_encoder"
if str(_VIZ) not in sys.path:
    sys.path.insert(0, str(_VIZ))

from utils.cases import cases

from data_norm.image_norm import load_rgb

from edit_encoder.edit.learn_y.augment import normalize
from edit_encoder.edit.learn_y.encoder import LearnYEncoder, checkpoint_file, encoder_name
from edit_encoder.edit.shared.cache import save_embeddings
from edit_encoder.eval.retrieval import print_table, retrieval_metrics
from edit_encoder.edit.shared.split import get_split
from edit_encoder.edit.unlearn.train import N_TRAIN, N_VAL, _device

_KS = (1, 5, 10)
_UNSET = object()


def evaluate(
    encoder: str,
    *,
    method: str = "lora8",
    loss: str | None = None,
    checkpoint: Path | None = None,
    seed: int = 42,
    n_train: int = N_TRAIN,
    n_val: int = N_VAL,
    batch_size: int = 32,
    ks: tuple[int, ...] = _KS,
    device: str | None = None,
    cache: bool = True,
    top_k: int | None = None,
    aug: str | None = None,
    label_col: str = "y16",
    eval_col: str | None = None,
    top_k_eval=_UNSET,
    score: bool = True,
) -> dict:
    """Encode the edited model and, unless ``score`` is false, score ``eval_col``.

    ``label_col`` selects the checkpoint. It is the column the editor was
    trained on. ``eval_col`` is the retrieval partition. Omit it to score the
    training column. ``top_k`` is the training class cap and stays part of the
    checkpoint name. ``top_k_eval`` is the class cap of the first score table.
    Omit it to reuse ``top_k``. ``None`` scores every class and skips that table.
    """
    from edit_encoder.edit.learn_y.data import eval_column, known_mask, label_column

    encoder = encoder.lower().strip()
    method = method.lower().strip()
    aug = normalize(aug)
    label_col = label_column(label_col)
    device = _device(device)
    path = Path(checkpoint) if checkpoint else checkpoint_file(
        encoder, method=method, top_k=top_k, loss=loss, aug=aug, label_col=label_col,
    )
    frame = cases("dscope").sort_values("case_id").reset_index(drop=True)
    del n_train, n_val
    name = encoder_name(encoder, method, top_k, loss, aug, label_col)
    model = LearnYEncoder(base=encoder, objective=method, checkpoint=path, alpha=1.0, device=device)
    print(f"[learn_y] encoding {len(frame)} images")
    embeddings = _encode(model, frame["path"].tolist(), batch_size=batch_size)

    folder = None
    if cache:
        folder = save_embeddings(
            "learn_y",
            name,
            "dscope",
            embeddings,
            frame["case_id"].astype(str).tolist(),
            meta={"base": encoder, "checkpoint": str(path),
                  "top_k": None if top_k is None else int(top_k),
                  "aug": aug, "label_col": label_col},
        )
        print(f"[learn_y] cached {folder}")
    if not score:
        return {
            "encoder": encoder,
            "label_col": label_col,
            "name": name,
            "checkpoint": str(path),
            "cache": None if folder is None else str(folder),
        }

    score_col = label_col if eval_col is None else eval_column(eval_col, frame.columns)
    subset = top_k if top_k_eval is _UNSET else top_k_eval
    labels = frame[score_col].astype(str).to_numpy()
    known = known_mask(labels)
    topk_names = _topk_names(labels, known, subset)
    in_topk = np.isin(labels, topk_names) if topk_names is not None else known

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
    all_orig = retrieval_metrics(orig, labels[all_masks["test"]], ks)
    top_orig = None
    if topk_names is not None:
        among = in_topk[all_masks["test"]]
        if int(among.sum()) > 1:
            top_orig = retrieval_metrics(orig[among], labels[all_masks["test"]][among], ks)

    report = {
        "encoder": encoder,
        "label_col": label_col,
        "eval_col": score_col,
        "name": name,
        "checkpoint": str(path),
        "seed": int(seed),
        "top_k": None if top_k is None else int(top_k),
        "top_k_eval": None if subset is None else int(subset),
        "aug": aug,
        "all_orig": all_orig,
        "all_after": all_after,
    }
    if folder is not None:
        report["cache"] = str(folder)
    if top_orig is not None:
        report["topk_orig"] = top_orig
        report["topk_after"] = top_after
        report["top_names"] = topk_names

    if topk_names is not None:
        rows = {"orig": top_orig}
        rows.update(top_after)
        print_table(name, f"top {len(topk_names)} {score_col}", rows, ks)
    all_rows = {"orig": all_orig}
    all_rows.update(all_after)
    print_table(name, f"all {score_col}", all_rows, ks)

    out = path.parent / "knn.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"[learn_y] saved {out}")
    return report


def _topk_names(labels, known, top_k: int | None):
    """Most common classes in ``labels``, or None when every known class is scored."""
    if top_k is None:
        return None
    import pandas as pd

    counts = pd.Series(np.asarray(labels)[np.asarray(known)]).astype(str).value_counts()
    if counts.empty:
        return None
    return counts.index[: int(top_k)].astype(str).tolist()


def _score(embeddings, labels, masks, ks) -> dict:
    scored = {}
    for part, keep in masks.items():
        if int(keep.sum()) > 1:
            scored[part] = retrieval_metrics(embeddings[keep], labels[keep], ks)
    return scored


def _encode_rows(encoder, frame, keep, batch_size, device):
    from edit_vlm.reasonedit.encoders import get_image_encoder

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


def _parse():
    parser = argparse.ArgumentParser(description="kNN diagnosis consistency for learn_y")
    parser.add_argument("--encoder", default="panderm", choices=["dinov2", "panderm", "biomedclip", "monet", "dermfm", "dermfm-aligned"])
    parser.add_argument("--method", default="last_block")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-train", type=int, default=N_TRAIN)
    parser.add_argument("--n-val", type=int, default=N_VAL)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ks", default="5,10,20")
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--top-k", type=int, default=None, help="training class cap, also the default first-table cap when --top-k-eval is omitted")
    parser.add_argument("--aug", default=None, choices=["mixup", "mixup_adapt", "interp_pixel"])
    parser.add_argument("--label-col", default="y16", help="training label: y16, y_mid, or y3")
    parser.add_argument("--eval-col", default=None, help="retrieval column; default is the training label")
    parser.add_argument(
        "--top-k-eval",
        default="unset",
        help="K most common eval classes in the first table. 0 scores every class only. Omit to reuse --top-k.",
    )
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
        aug=args.aug,
        label_col=args.label_col,
        eval_col=args.eval_col,
        top_k_eval=_parse_top_k_eval(args.top_k_eval),
    )


def _parse_top_k_eval(value: str):
    text = str(value).strip().lower()
    if text == "unset":
        return _UNSET
    if text in {"", "0", "none", "all"}:
        return None
    return int(text)


if __name__ == "__main__":
    _parse()
