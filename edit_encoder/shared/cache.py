"""One folder per edited encoder. The folder name is the id the viz lists.

    edit_encoder/.cache/{direction}/{name}/
        adapter.pt or W.npz
        {mode}_embeddings.npy
        {mode}_case_ids.npy
        meta.json

``name`` is what the interface dropdown shows, for example
``learny-panderm-last_block-infonce-top3dx`` or ``residualize_ols-panderm``.
The interface reads the embedding files. It does not load the weights.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CACHE_ROOT = Path(__file__).resolve().parents[1] / ".cache"


def run_dir(direction: str, name: str) -> Path:
    return CACHE_ROOT / direction / name


def save_embeddings(
    direction: str,
    name: str,
    mode: str,
    embeddings: np.ndarray,
    case_ids: list[str],
    *,
    meta: dict | None = None,
) -> Path:
    """Store embeddings aligned with ``case_ids``. Returns the run folder."""
    if len(embeddings) != len(case_ids):
        raise ValueError("embeddings and case_ids must have the same length")
    folder = run_dir(direction, name)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / f"{mode}_embeddings.npy", np.asarray(embeddings, dtype=np.float32))
    np.save(folder / f"{mode}_case_ids.npy", np.asarray([str(case_id) for case_id in case_ids]))
    blob = {}
    meta_path = folder / "meta.json"
    if meta_path.is_file():
        blob = json.loads(meta_path.read_text())
    blob.update(meta or {})
    blob["name"] = name
    blob["direction"] = direction
    modes = set(blob.get("modes") or [])
    modes.add(mode)
    blob["modes"] = sorted(modes)
    meta_path.write_text(json.dumps(blob, indent=2))
    return folder


def load_embeddings(name: str, mode: str):
    """``(embeddings, case_ids)`` for a cached encoder, or None."""
    if not CACHE_ROOT.is_dir():
        return None
    for folder in CACHE_ROOT.glob(f"*/{name}"):
        embeddings = folder / f"{mode}_embeddings.npy"
        case_ids = folder / f"{mode}_case_ids.npy"
        if embeddings.is_file() and case_ids.is_file():
            return np.load(embeddings), np.load(case_ids)
    return None


def cached_names() -> list[str]:
    """Encoder names that have plottable dscope embeddings."""
    if not CACHE_ROOT.is_dir():
        return []
    names = []
    for folder in sorted(CACHE_ROOT.glob("*/*")):
        if folder.is_dir() and (folder / "dscope_embeddings.npy").is_file():
            names.append(folder.name)
    return names
