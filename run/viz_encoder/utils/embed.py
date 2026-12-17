"""Encode the image table with one of the retrieval encoders, and cache it."""

from __future__ import annotations

import sys
import zipfile

import numpy as np

from .paths import CACHE, REPO

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def embed(df, encoder: str, *, batch_size: int = 8, device: str | None = None) -> np.ndarray:
    """Return ``[N, D]`` image embeddings, aligned with ``df``.

    A later call with the same encoder and mode reuses ``viz/.cache`` whenever
    every requested case is already there, including a subset of a full run.
    The cache is checked before any encoder import, so a hit stays on CPU.
    """
    name = encoder.strip().lower()
    mode = str(df["image_mode"].iloc[0])
    ids = df["case_id"].astype(str).tolist()
    cached = _slice(name, mode, ids)
    if cached is not None:
        print(f"[embed] cache hit {name} {mode}: {cached.shape}")
        return cached

    import torch
    from edit_vlm.reasonedit.encoders import get_image_encoder
    from data_norm.image_norm import load_rgb

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if str(device).startswith("cpu"):
        print(f"[embed] no GPU visible; encoding {len(ids)} {mode} images on CPU with {name}")
    model = get_image_encoder(name, device=device)
    rows = []
    paths = df["path"].tolist()
    step = max(int(batch_size), 1)
    for start in range(0, len(paths), step):
        images = [load_rgb(path) for path in paths[start:start + step]]
        rows.append(model.encode(images).detach().cpu().numpy().astype(np.float32))
        for image in images:
            image.close()
        done = min(start + step, len(paths))
        print(f"[embed] {name} {done}/{len(paths)}", flush=True)
    encoded = np.concatenate(rows, axis=0)
    _save(name, mode, ids, encoded)
    print(f"[embed] saved {name} {mode}: {encoded.shape}")
    return encoded


ENCODERS = ("panderm", "biomedclip", "dinov2", "monet", "dermfm", "dermfm-aligned")
# ``prepare`` keeps the original three unless ``names`` is passed, so the
# explore notebook does not start a MONET or DermFM download on its own.
_PREPARE = ("panderm", "biomedclip", "dinov2")
# A trained adapter is an extra name, for example "learny-panderm-infonce".


def encoder_names() -> tuple[str, ...]:
    """Base encoders plus any edited encoder that already has cached embeddings."""
    extra = []
    try:
        from edit_encoder.edit.shared.cache import cached_names
        extra = cached_names()
    except Exception:
        extra = []
    names = list(ENCODERS)
    for name in extra:
        if name not in names:
            names.append(name)
    return tuple(names)


def load(df, encoder: str):
    """Cached embeddings aligned with ``df``, or None when that file is not ready.

    This never encodes. A missing file, or one still being written, returns None.
    """
    name = encoder.strip().lower()
    mode = str(df["image_mode"].iloc[0])
    try:
        return _slice(name, mode, df["case_id"].astype(str).tolist())
    except (OSError, ValueError, zipfile.BadZipFile):
        return None


def prepare(*, batch_size: int = 8, device: str | None = None, names: tuple[str, ...] | None = None):
    """Cache encoders and image modes under ``viz/.cache``. Skips what is already there.

    With no ``names``, this is panderm, biomedclip, and dinov2. Pass
    ``names=ENCODERS`` to fill MONET and DermFM as well.
    """
    from .cases import MODES, cases

    chosen = _PREPARE if names is None else tuple(names)
    for mode in MODES:
        df = cases(mode)
        for name in chosen:
            embed(df, name, batch_size=batch_size, device=device)


def _cache(encoder: str, mode: str):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{encoder}_{mode}.npz"
    legacy = REPO / "run" / "viz_encoder" / "cache" / f"{encoder}_{mode}.npz"
    if not path.exists() and legacy.exists():
        path.write_bytes(legacy.read_bytes())
        print(f"[embed] moved {legacy.name} into viz/.cache")
    return path


def _slice(encoder: str, mode: str, ids: list[str]):
    path = _cache(encoder, mode)
    if path.exists():
        blob = np.load(path, allow_pickle=False)
        saved = [str(case_id) for case_id in blob["case_id"]]
        encoded = np.asarray(blob["X"], dtype=np.float32)
    else:
        loaded = _edited(encoder, mode)
        if loaded is None:
            return None
        encoded, saved_ids = loaded
        saved = [str(case_id) for case_id in saved_ids]
        encoded = np.asarray(encoded, dtype=np.float32)
    position = {case_id: i for i, case_id in enumerate(saved)}
    if any(case_id not in position for case_id in ids):
        return None
    return encoded[[position[case_id] for case_id in ids]]


def _edited(encoder: str, mode: str):
    """Embeddings written by an edit_encoder run, or None."""
    try:
        from edit_encoder.edit.shared.cache import load_embeddings
    except Exception:
        return None
    return load_embeddings(encoder, mode)


def _save(encoder: str, mode: str, ids: list[str], encoded: np.ndarray):
    np.savez_compressed(_cache(encoder, mode), X=encoded, case_id=np.array(ids))
