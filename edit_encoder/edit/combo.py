"""One geometry from three independent choices, then one retrieval score.

``pretrained`` is the frozen encoder.
``image`` is ``none``, ``center``, ``yolo_lesion``, or ``malvil``.
``y`` is ``none`` (frozen encoder), or ``{loss}_all`` / ``{loss}_top{k}``,
for example ``infonce_all`` or ``infonce_top3``.
``train_y`` is the column that learn-y supervises (``y16``, ``y_mid``, ``y3``).
``eval_y`` is the column the kNN tables use. It can be any case column
and does not change the cached embeddings.
Label-Y always finetunes the last transformer block, so the block is not
part of the name. Augmentation is not part of it either.

Axis-aligned combos reuse the caches already written by the pretrain,
image-editor, and learn_y notebooks. A crop together with a label-Y
finetune is encoded into ``edit_encoder/.cache/combo/``.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
VIZ = REPO / "run" / "viz_encoder"
VIZ_CACHE = VIZ / ".cache"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from edit_encoder.edit.shared.cache import CACHE_ROOT, run_dir

PRETRAINED = (
    "panderm", "monet", "dermfm", "dermfm-aligned", "biomedclip", "dinov2",
    "dermatollama-mean_pool", "dermatollama-last_token",
    "medgemma-mean_pool", "medgemma-last_token",
)
Y_BASES = PRETRAINED
IMAGE_EDITS = ("yolo_lesion", "malvil", "center")
Y_LOSSES = ("infonce", "supcon")
Y_TOPS = (3, 8)
DATASET_MODES = ("dscope", "photo", "combined")
NONE = "none"
# Every label-Y combo finetunes the last transformer block.
_Y_METHOD = "last_block"

_Y_RE = re.compile(r"^(?:last_block_)?(infonce|supcon)_(?:all|top(\d+))$")
_KS = (1, 5, 10)


def y_token(loss: str, top_k: int | None) -> str:
    """``infonce_all`` uses every diagnosis. ``infonce_top3`` keeps the three largest."""
    if top_k is None:
        return f"{loss}_all"
    return f"{loss}_top{int(top_k)}"


def y_choices() -> list[str]:
    tokens = []
    for loss in Y_LOSSES:
        tokens.append(y_token(loss, None))
        tokens.extend(y_token(loss, top) for top in Y_TOPS)
    return tokens


def parse_y(token: str | None) -> dict | None:
    """``None`` when the combo keeps the frozen encoder.

    A finetune returns last-block ``loss`` and ``top_k``. ``top_k is None``
    means every diagnosis (``infonce_all`` / ``supcon_all``).
    """
    text = NONE if token is None else str(token).strip().lower().replace("-", "_")
    if text in ("", NONE):
        return None
    match = _Y_RE.fullmatch(text)
    top_k = None if match and match.group(2) is None else (int(match.group(2)) if match else None)
    if match is None or (top_k is not None and top_k not in Y_TOPS):
        known = ", ".join(y_choices())
        raise ValueError(f"edit y must be none or one of {known}, got {token!r}")
    return {"method": _Y_METHOD, "loss": match.group(1), "top_k": top_k}


def normalize(pretrained: str, image: str | None = None, y: str | None = None) -> tuple[str, str, str]:
    base = str(pretrained or "").strip().lower()
    crop = NONE if image is None else str(image).strip().lower().replace("-", "_")
    if crop == "":
        crop = NONE
    label = NONE if y is None else str(y).strip().lower().replace("-", "_")
    if label == "":
        label = NONE
    if base not in PRETRAINED:
        raise ValueError(f"pretrained must be one of {PRETRAINED}, got {pretrained!r}")
    if crop != NONE and crop not in IMAGE_EDITS:
        known = (NONE,) + IMAGE_EDITS
        raise ValueError(f"edit image must be one of {known}, got {image!r}")
    if label != NONE:
        spec = parse_y(label)
        label = y_token(spec["loss"], spec["top_k"])
    return base, crop, label


def y_menu() -> list[dict]:
    """One group per loss. ``all`` uses every diagnosis; ``top3`` and ``top8`` keep the largest."""
    groups = []
    for loss in Y_LOSSES:
        tops = [None, *Y_TOPS]
        options = [{"value": y_token(loss, top), "label": y_token(loss, top)} for top in tops]
        groups.append({"label": loss, "options": options})
    return groups


def model_name(pretrained: str, y: str | None = None, label_col: str = "y16") -> str:
    """Encoder id used to encode images. Frozen name, or the learn_y checkpoint name."""
    base, _, label = normalize(pretrained, NONE, y)
    spec = parse_y(label)
    if spec is None:
        return base
    from edit_encoder.edit.learn_y.encoder import encoder_name

    return encoder_name(base, spec["method"], spec["top_k"], spec["loss"], label_col=label_col)


def combo_key(pretrained: str, image: str, y: str, train_label: str = "y16") -> str:
    from edit_encoder.edit.learn_y.data import grain_suffix

    base, crop, label = normalize(pretrained, image, y)
    return f"{base}--{crop}--{label}--{grain_suffix(train_label)}"


def label_of(pretrained: str, image: str, y: str) -> str:
    base, crop, label = normalize(pretrained, image, y)
    return f"{base} · {crop} · {label}"


def locate(pretrained: str, image: str | None, y: str | None, mode: str, train_label: str = "y16") -> Path | None:
    """Cache file or run folder for this combo, or None when it has not been written."""
    base, crop, label = normalize(pretrained, image, y)
    mode = _dataset(mode)
    if crop == NONE and label == NONE:
        path = VIZ_CACHE / f"{base}_{mode}.npz"
        return path if path.is_file() else None
    if mode != "dscope":
        return None
    folder = _folder(base, crop, label, train_label)
    embeddings = folder / f"{mode}_embeddings.npy"
    case_ids = folder / f"{mode}_case_ids.npy"
    if embeddings.is_file() and case_ids.is_file():
        return folder
    return None


def boxes_path(pretrained: str, image: str | None, y: str | None = None, train_label: str = "y16") -> Path | None:
    """Bounding-box table for an image editor, if that run wrote one."""
    base, crop, label = normalize(pretrained, image, y)
    if crop == NONE:
        return None
    candidates = []
    if label != NONE:
        candidates.append(run_dir("combo", combo_key(base, crop, label, train_label)) / "boxes.csv")
    candidates.append(run_dir("unlearn", f"image_editors_{crop}-{base}") / "boxes.csv")
    for path in candidates:
        if path.is_file():
            return path
    return None


def load(df, pretrained: str, image: str | None = None, y: str | None = None, train_label: str = "y16"):
    """Embeddings aligned with ``df``, or None when that combo is not cached."""
    import numpy as np

    base, crop, label = normalize(pretrained, image, y)
    mode = str(df["image_mode"].iloc[0])
    ids = df["case_id"].astype(str).tolist()
    if crop == NONE and label == NONE:
        _ensure_viz()
        from utils.embed import load as load_viz

        return load_viz(df, base)
    folder = locate(base, crop, label, mode, train_label=train_label)
    if folder is None:
        return None
    try:
        embeddings, saved = _read_folder(folder, mode)
    except (OSError, ValueError):
        return None
    position = {case_id: i for i, case_id in enumerate(saved)}
    if any(case_id not in position for case_id in ids):
        return None
    return np.asarray(embeddings, dtype=np.float32)[[position[case_id] for case_id in ids]]


def menu() -> dict:
    """Choices for the three dropdowns, plus combos that already have embeddings."""
    return {
        "pretrained": list(PRETRAINED),
        "image": [NONE, *IMAGE_EDITS],
        "y": y_menu(),
        "ready": ready(),
    }


def ready() -> list[dict]:
    """Cached combos the interface can open. Augmented learn_y runs are omitted."""
    found = []
    if VIZ_CACHE.is_dir():
        for path in sorted(VIZ_CACHE.glob("*.npz")):
            parsed = _parse_viz_name(path.stem)
            if parsed is not None:
                base, mode = parsed
                found.append(_item(base, NONE, NONE, mode))
    learn = CACHE_ROOT / "learn_y"
    if learn.is_dir():
        for folder in sorted(learn.iterdir()):
            if not folder.is_dir() or "-aug_" in folder.name:
                continue
            if not (folder / "dscope_embeddings.npy").is_file():
                continue
            parsed = _parse_learny_dir(folder.name)
            if parsed is not None:
                base, token, train_label = parsed
                found.append(_item(base, NONE, token, "dscope", train_label))
    unlearn = CACHE_ROOT / "unlearn"
    if unlearn.is_dir():
        for folder in sorted(unlearn.iterdir()):
            if not folder.is_dir() or not (folder / "dscope_embeddings.npy").is_file():
                continue
            parsed = _parse_image_dir(folder.name)
            if parsed is not None:
                base, crop = parsed
                found.append(_item(base, crop, NONE, "dscope"))
    combo_root = CACHE_ROOT / "combo"
    if combo_root.is_dir():
        for folder in sorted(combo_root.iterdir()):
            if not folder.is_dir() or not (folder / "dscope_embeddings.npy").is_file():
                continue
            parsed = _parse_combo_dir(folder.name)
            if parsed is not None:
                base, crop, token, train_label = parsed
                found.append(_item(base, crop, token, "dscope", train_label))
    return found


def run(
    *,
    pretrained: str,
    image: str = NONE,
    y: str = NONE,
    mode: str = "dscope",
    device: str | None = None,
    seed: int = 42,
    batch_size: int = 32,
    overwrite: bool = False,
    train_y: str = "y16",
    eval_y: str = "y16",
    top_k_eval: int | None = 3,
    **train,
) -> dict:
    """Fit whatever this combo still needs, encode, and score one retrieval column.

    ``train_y`` supervises learn-y. ``eval_y`` is only the kNN partition.
    A cached combo is loaded and scored without encoding again, unless
    ``overwrite`` is set. Changing ``eval_y`` or ``top_k_eval`` does not
    refit.
    """
    from edit_encoder.edit.learn_y.data import eval_column, label_column

    if "label_col" in train:
        train_y = train.pop("label_col")
    if "train_label" in train:
        train_y = train.pop("train_label")
    if "eval_label" in train:
        eval_y = train.pop("eval_label")
    train_label = label_column(train_y)
    top_k_eval = _parse_top_k_eval(top_k_eval)
    base, crop, label = normalize(pretrained, image, y)
    mode = _dataset(mode)
    if mode != "dscope" and (crop != NONE or label != NONE):
        raise ValueError(
            "Image edits and label-Y finetunes are stored for dscope. "
            "Use mode='dscope', or image='none' and y='none' for photo and combined."
        )
    if label != NONE and base not in Y_BASES:
        raise ValueError(f"label-Y finetune is not set up for {base}. Choose one of {Y_BASES}.")
    columns = _diagnosis_frame(mode).columns
    eval_label = eval_column(eval_y, columns)
    trained = train_label if label != NONE else None
    print(
        f"[combo] {label_of(base, crop, label)} · {mode}"
        + (f" · train={train_label}" if trained else "")
        + f" · eval={eval_label}"
        + (f" · top {top_k_eval}" if top_k_eval else " · every class"),
        flush=True,
    )
    cached = None if overwrite else locate(base, crop, label, mode, train_label=train_label)
    if cached is not None:
        print(f"[combo] reusing {cached}")
        report = _score_cached(
            base, crop, label, mode, cached, eval_label=eval_label, top_k_eval=top_k_eval,
        )
    elif crop == NONE and label == NONE:
        report = _run_pretrained(
            base, mode, device=device, batch_size=batch_size, overwrite=overwrite,
            eval_label=eval_label, top_k_eval=top_k_eval,
        )
    elif label == NONE:
        report = _run_image(
            base, crop, device=device, seed=seed, batch_size=batch_size, overwrite=overwrite,
            eval_label=eval_label, top_k_eval=top_k_eval,
        )
    elif crop == NONE:
        report = _run_y(
            base, label, device=device, seed=seed, batch_size=batch_size, overwrite=overwrite,
            train_label=train_label, eval_label=eval_label, top_k_eval=top_k_eval, **train,
        )
    else:
        report = _run_joint(
            base, crop, label,
            device=device, seed=seed, batch_size=batch_size, overwrite=overwrite,
            train_label=train_label, eval_label=eval_label, top_k_eval=top_k_eval, **train,
        )
    report.pop("eval_label", None)
    report["train_y"] = trained
    report["eval_y"] = eval_label
    report["reused"] = cached is not None
    return report


def _run_pretrained(
    base: str, mode: str, *, device, batch_size: int, overwrite: bool, eval_label: str, top_k_eval: int | None,
) -> dict:
    import torch

    _ensure_viz()
    from utils.cases import cases
    from utils.embed import embed

    if overwrite:
        path = VIZ_CACHE / f"{base}_{mode}.npz"
        if path.is_file():
            path.unlink()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    frame = cases(mode)
    encoded = embed(frame, base, batch_size=batch_size, device=device)
    report = _score_rows(
        label_of(base, NONE, NONE),
        encoded,
        frame["case_id"].astype(str).tolist(),
        frame,
        eval_label=eval_label,
        top_k_eval=top_k_eval,
    )
    report.update(pretrained=base, image=NONE, y=NONE, mode=mode, cache=str(VIZ_CACHE / f"{base}_{mode}.npz"))
    return report


def _run_image(
    base: str, crop: str, *, device, seed: int, batch_size: int, overwrite: bool,
    eval_label: str, top_k_eval: int | None,
) -> dict:
    from edit_encoder.edit.unlearn.editors import get_editor

    editor = get_editor(f"image_editors_{crop}")
    folder = editor.fit(
        encoder=base,
        device=device,
        seed=seed,
        batch_size=batch_size,
        eval_batch=batch_size,
        overwrite=overwrite,
    )
    report = _score_cached(
        base, crop, NONE, "dscope", folder, eval_label=eval_label, top_k_eval=top_k_eval,
    )
    report.update(pretrained=base, image=crop, y=NONE, mode="dscope")
    return report


def _run_y(
    base: str, label: str, *, device, seed: int, batch_size: int, overwrite: bool,
    train_label: str = "y16", eval_label: str = "y16", top_k_eval: int | None = 3, **train,
) -> dict:
    from edit_encoder.edit.learn_y.editors import get_editor

    spec = parse_y(label)
    editor = get_editor(spec["method"])
    fit_args = _fit_args(base, spec, device=device, seed=seed, batch_size=batch_size,
                         overwrite=overwrite, label_col=train_label, **train)
    checkpoint = editor.fit(**fit_args)
    editor.apply(
        checkpoint=checkpoint,
        encoder=base,
        loss=spec["loss"],
        top_k=spec["top_k"],
        aug=None,
        device=device,
        seed=seed,
        eval_batch=batch_size,
        label_col=train_label,
        score=False,
    )
    cached = locate(base, NONE, label, "dscope", train_label=train_label)
    if cached is None:
        raise RuntimeError(f"learn_y finished without cached embeddings for {model_name(base, label, train_label)}")
    report = _score_cached(
        base, NONE, label, "dscope", cached, eval_label=eval_label, top_k_eval=top_k_eval,
    )
    report.update(pretrained=base, image=NONE, y=label, mode="dscope")
    return report


def _run_joint(
    base: str,
    crop: str,
    label: str,
    *,
    device,
    seed: int,
    batch_size: int,
    overwrite: bool,
    train_label: str = "y16",
    eval_label: str = "y16",
    top_k_eval: int | None = 3,
    **train,
) -> dict:
    """Finetune on the raw images, then encode the cropped images with that checkpoint."""
    import torch

    from edit_encoder.edit.learn_y.editors import get_editor as get_y
    from edit_encoder.edit.shared.cache import save_embeddings
    from edit_encoder.edit.unlearn.editors import get_editor as get_image
    from edit_encoder.edit.unlearn.editors.image_editors._base import _encode

    spec = parse_y(label)
    y_editor = get_y(spec["method"])
    y_editor.fit(**_fit_args(
        base, spec, device=device, seed=seed, batch_size=batch_size, overwrite=overwrite,
        label_col=train_label, **train,
    ))
    kept = get_image(f"image_editors_{crop}").boxes(overwrite=overwrite)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    encoded = _encode(kept, model_name(base, label, label_col=train_label), device, batch_size)
    folder = save_embeddings(
        "combo",
        combo_key(base, crop, label, train_label),
        "dscope",
        encoded,
        kept["case_id"].astype(str).tolist(),
        meta={
            "pretrained": base,
            "image": crop,
            "y": label,
            "train_y": train_label,
            "base": base,
            "editor": f"image_editors_{crop}",
        },
    )
    kept.to_csv(folder / "boxes.csv", index=False)
    print(f"[combo] cached {folder}")
    report = _score_rows(
        label_of(base, crop, label),
        encoded,
        kept["case_id"].astype(str).tolist(),
        _diagnosis_frame("dscope"),
        baseline=_baseline_rows(base, "dscope"),
        eval_label=eval_label,
        top_k_eval=top_k_eval,
    )
    report.update(pretrained=base, image=crop, y=label, mode="dscope", cache=str(folder))
    return report


def _fit_args(base, spec, *, device, seed, batch_size, overwrite, label_col="y16", **train) -> dict:
    args = dict(
        encoder=base,
        loss=spec["loss"],
        top_k=spec["top_k"],
        aug=None,
        device=device,
        seed=seed,
        batch_size=batch_size,
        overwrite=overwrite,
        label_col=label_col,
    )
    for key in ("lr", "epochs", "patience", "temperature"):
        if train.get(key) is not None:
            args[key] = train[key]
    return args


def _parse_top_k_eval(value) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip().lower()
    if text in {"", "none", "all"}:
        return None
    count = int(text)
    return None if count < 1 else count


def _score_cached(
    base: str, crop: str, label: str, mode: str, path: Path, *, eval_label: str, top_k_eval: int | None,
) -> dict:
    if path.is_file():
        embeddings, case_ids = _read_npz(path)
    else:
        embeddings, case_ids = _read_folder(path, mode)
    report = _score_rows(
        label_of(base, crop, label),
        embeddings,
        case_ids,
        _diagnosis_frame(mode),
        baseline=None if crop == NONE and label == NONE else _baseline_rows(base, mode),
        eval_label=eval_label,
        top_k_eval=top_k_eval,
    )
    report.update(pretrained=base, image=crop, y=label, mode=mode, cache=str(path))
    return report


def _score_rows(
    title: str, embeddings, case_ids, frame, baseline=None, *, eval_label: str = "y16", top_k_eval: int | None = 3,
) -> dict:
    import numpy as np

    from edit_encoder.edit.learn_y.data import eval_column, known_mask
    from edit_encoder.eval.retrieval import print_table, retrieval_metrics
    from edit_encoder.edit.shared.split import get_split

    col = eval_column(eval_label, frame.columns)
    split = get_split()
    aligned, labels, ids = _align(embeddings, case_ids, frame, col)
    known = known_mask(labels)
    base_pack = None
    if baseline is not None:
        base_emb, base_ids = baseline
        base_aligned, base_labels, base_case_ids = _align(base_emb, base_ids, frame, col)
        base_pack = (base_aligned, base_labels, base_case_ids, known_mask(base_labels))

    subsets = [("all", known, f"all {col}")]
    top_names = None
    if top_k_eval:
        present = labels[known]
        if len(present):
            values, counts = np.unique(present, return_counts=True)
            top_names = values[np.argsort(-counts)][: int(top_k_eval)].astype(str).tolist()
            subsets.insert(0, ("top", known & np.isin(labels, top_names), f"top {len(top_names)} {col}: " + ", ".join(top_names)))

    metrics = {}
    raw_title = title.split(" · ")[0] + " raw"
    for key, mask, scope in subsets:
        if base_pack is not None:
            base_aligned, base_labels, base_case_ids, base_known = base_pack
            base_mask = base_known if key == "all" else base_known & np.isin(base_labels, top_names)
            raw_rows = _split_scores(base_aligned, base_labels, base_case_ids, base_mask, split, retrieval_metrics)
            print_table(raw_title, scope, raw_rows)
            metrics[f"raw_{key}"] = raw_rows
        rows = _split_scores(aligned, labels, ids, mask, split, retrieval_metrics)
        print_table(title, scope, rows)
        metrics[key] = rows
    return {
        "name": title,
        "eval_y": col,
        "top_k_eval": None if not top_k_eval else int(top_k_eval),
        "top_names": top_names,
        "metrics": metrics,
    }


def _split_scores(embeddings, labels, ids, known, split, retrieval_metrics) -> dict:
    import numpy as np

    rows = {}
    masks = {"all": known}
    for part in ("train", "val", "test"):
        part_ids = set(split[part])
        masks[part] = known & np.array([case_id in part_ids for case_id in ids])
    for name, mask in masks.items():
        if int(mask.sum()) > 1:
            rows[name] = retrieval_metrics(embeddings[mask], labels[mask], _KS)
    return rows


def _align(embeddings, case_ids, frame, label_col: str = "y16"):
    import numpy as np

    saved = [str(case_id) for case_id in case_ids]
    position = {case_id: i for i, case_id in enumerate(saved)}
    keep = [case_id in position for case_id in frame["case_id"].astype(str)]
    sub = frame.loc[keep]
    order = [position[case_id] for case_id in sub["case_id"].astype(str)]
    labels = sub[label_col].astype(str).to_numpy()
    ids = sub["case_id"].astype(str).tolist()
    return np.asarray(embeddings, dtype=np.float32)[order], labels, ids


def _baseline_rows(base: str, mode: str):
    path = locate(base, NONE, NONE, mode)
    if path is None:
        print(f"[combo] no raw {base} {mode} cache; the before table is skipped")
        return None
    if path.is_file():
        return _read_npz(path)
    return _read_folder(path, mode)


def _diagnosis_frame(mode: str):
    _ensure_viz()
    from utils.cases import cases

    frame = cases(mode)
    frame["case_id"] = frame["case_id"].astype(str)
    return frame


def _read_npz(path: Path):
    import numpy as np

    blob = np.load(path, allow_pickle=False)
    ids = [str(case_id) for case_id in blob["case_id"]]
    return np.asarray(blob["X"], dtype=np.float32), ids


def _read_folder(folder: Path, mode: str):
    import numpy as np

    embeddings = np.load(folder / f"{mode}_embeddings.npy")
    case_ids = [str(case_id) for case_id in np.load(folder / f"{mode}_case_ids.npy", allow_pickle=True).tolist()]
    return embeddings, case_ids


def _folder(base: str, crop: str, label: str, train_label: str = "y16") -> Path:
    if crop == NONE and label == NONE:
        raise ValueError("the frozen combo lives in viz/.cache, not a run folder")
    if label == NONE:
        return run_dir("unlearn", f"image_editors_{crop}-{base}")
    if crop == NONE:
        return run_dir("learn_y", model_name(base, label, label_col=train_label))
    return run_dir("combo", combo_key(base, crop, label, train_label))


def _dataset(mode: str) -> str:
    mode = str(mode or "").strip().lower()
    if mode not in DATASET_MODES:
        raise ValueError(f"mode must be one of {DATASET_MODES}, got {mode!r}")
    return mode


def _item(pretrained: str, image: str, y: str, mode: str, train_label: str = "y16") -> dict:
    return {
        "pretrained": pretrained,
        "image": image,
        "y": y,
        "mode": mode,
        "train_label": train_label,
    }


def _parse_viz_name(stem: str):
    for mode in DATASET_MODES:
        suffix = f"_{mode}"
        if stem.endswith(suffix):
            base = stem[: -len(suffix)]
            if base in PRETRAINED:
                return base, mode
    return None


def _split_grain(name: str) -> tuple[str, str] | None:
    """Drop a trailing train grain. Old unsuffixed folders are not this scheme."""
    for suffix, grain in (("-y_mid", "y_mid"), ("-y16", "y16"), ("-y3", "y3")):
        if name.endswith(suffix):
            return name[: -len(suffix)], grain
    return None


def _parse_learny_dir(name: str):
    if not name.startswith("learny-") or "-aug_" in name:
        return None
    split = _split_grain(name[len("learny-"):])
    if split is None:
        return None
    rest, train_label = split
    match = re.search(r"-top(\d+)dx$", rest)
    if match:
        top = int(match.group(1))
        rest = rest[: match.start()]
    else:
        top = None
    loss = None
    for candidate in Y_LOSSES:
        suffix = f"-{candidate}"
        if rest.endswith(suffix):
            loss = candidate
            rest = rest[: -len(suffix)]
            break
    if loss is None or not rest.endswith(f"-{_Y_METHOD}"):
        return None
    rest = rest[: -(len(_Y_METHOD) + 1)]
    if rest not in PRETRAINED:
        return None
    return rest, y_token(loss, top), train_label


def _parse_image_dir(name: str):
    if not name.startswith("image_editors_"):
        return None
    rest = name[len("image_editors_"):]
    for crop in sorted(IMAGE_EDITS, key=len, reverse=True):
        prefix = crop + "-"
        if rest.startswith(prefix):
            base = rest[len(prefix):]
            if base in PRETRAINED:
                return base, crop
    return None


def _parse_combo_dir(name: str):
    parts = name.split("--")
    if len(parts) != 4:
        return None
    grain = {"y16": "y16", "y_mid": "y_mid", "y3": "y3"}.get(parts[3])
    if grain is None:
        return None
    train_label = grain
    parts = parts[:3]
    try:
        base, crop, label = normalize(*parts)
    except ValueError:
        return None
    return base, crop, label, train_label


def _ensure_viz() -> None:
    viz = str(VIZ)
    if viz not in sys.path:
        sys.path.insert(0, viz)
