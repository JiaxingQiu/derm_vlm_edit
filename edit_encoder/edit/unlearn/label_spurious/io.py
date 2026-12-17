"""Shared image loading, score plots, and per-artifact CSV output."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

_REPO = Path(__file__).resolve().parents[4]
_VIZ = _REPO / "run" / "viz_encoder"
TMP = Path(__file__).resolve().parent / "tmp"
RESULTS = Path(__file__).resolve().parent / "ai_labels"


def load_cases() -> pd.DataFrame:
    """All dermoscopy images joined to MIDAS metadata."""
    if str(_VIZ) not in sys.path:
        sys.path.insert(0, str(_VIZ))
    from utils.cases import cases

    return cases("dscope")


def load_rgb(path: str, max_side: int) -> np.ndarray:
    """RGB array resized so the long side is at most ``max_side``."""
    with Image.open(path) as image:
        image.draft("RGB", (max_side, max_side))
        image = image.convert("RGB")
        image.thumbnail((max_side, max_side), Image.BILINEAR)
        return np.asarray(image)


def save_scores(name: str, frame: pd.DataFrame) -> Path:
    """Write one artifact checkpoint to ``tmp/{name}.csv``."""
    TMP.mkdir(parents=True, exist_ok=True)
    path = TMP / f"{name}.csv"
    frame.to_csv(path, index=False)
    print(f"[label] wrote {path} ({len(frame)} rows)")
    return path


def load_checkpoint(name: str) -> pd.DataFrame | None:
    """Return ``tmp/{name}.csv`` when it already exists."""
    path = TMP / f"{name}.csv"
    if not path.is_file():
        return None
    table = pd.read_csv(path)
    if "case_id" in table.columns:
        table["case_id"] = table["case_id"].astype(str)
    print(f"[{name}] loaded {path.name} ({len(table)} rows)")
    return table


def merge_labels() -> dict[str, pd.DataFrame]:
    """Write one ``ai_labels/spurious_labels_{model}.csv`` per model that has labels.

    Pixel checkpoints are included in every model file. A model's VLM files are
    the ones named ``tmp/{artifact}_{model}.csv``.
    """
    from edit_encoder.edit.unlearn.label_spurious.clients import MODELS

    pixel_tables: list[pd.DataFrame] = []
    by_model: dict[str, list[pd.DataFrame]] = {model: [] for model in MODELS}
    for path in sorted(TMP.glob("*.csv")):
        if path.stem.endswith("_raw"):
            continue
        table = pd.read_csv(path)
        if "case_id" not in table.columns:
            continue
        table["case_id"] = table["case_id"].astype(str)
        model = next((name for name in MODELS if path.stem.endswith(f"_{name}")), None)
        if model is None:
            pixel_tables.append(table)
        else:
            by_model[model].append(table)

    written = {}
    RESULTS.mkdir(parents=True, exist_ok=True)
    for model, tables in by_model.items():
        if not tables:
            continue
        merged = _join(pixel_tables + tables)
        out = RESULTS / f"spurious_labels_{model}.csv"
        merged.to_csv(out, index=False)
        print(f"[label] wrote {out} ({len(merged)} rows, {merged.shape[1]} columns)")
        written[model] = merged
    return written


def _join(tables: list[pd.DataFrame]) -> pd.DataFrame:
    merged = tables[0]
    for table in tables[1:]:
        overlap = [column for column in table.columns if column != "case_id" and column in merged.columns]
        merged = merged.merge(table.drop(columns=overlap), on="case_id", how="outer")
    return merged


def plot_distribution(cases_frame: pd.DataFrame, scored: pd.DataFrame, score_col: str, k: int = 6) -> None:
    """Histogram plus a grid of the lowest and highest scoring images."""
    import matplotlib.pyplot as plt

    values = scored[score_col].to_numpy(dtype=float)
    quantiles = np.quantile(values, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    labels = ["min", "p10", "p25", "p50", "p75", "p90", "max"]
    print("  ".join(f"{name}={value:.4f}" for name, value in zip(labels, quantiles)))

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(values, bins=40, color="#4c78a8")
    ax.set_xlabel(score_col)
    ax.set_ylabel("images")
    fig.tight_layout()
    plt.show()

    merged = cases_frame[["case_id", "path"]].copy()
    merged["case_id"] = merged["case_id"].astype(str)
    scored = scored.copy()
    scored["case_id"] = scored["case_id"].astype(str)
    merged = merged.merge(scored, on="case_id").sort_values(score_col)
    _grid(merged.head(k), score_col, "lowest")
    _grid(merged.tail(k), score_col, "highest")


def _grid(rows: pd.DataFrame, score_col: str, title: str) -> None:
    import matplotlib.pyplot as plt

    rows = rows.reset_index(drop=True)
    fig, axes = plt.subplots(1, len(rows), figsize=(2.2 * len(rows), 2.6))
    if len(rows) == 1:
        axes = [axes]
    for ax, row in zip(axes, rows.itertuples(index=False)):
        ax.imshow(Image.open(row.path).convert("RGB").resize((256, 256)))
        ax.set_title(f"{getattr(row, score_col):.3f}", fontsize=9)
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    plt.show()
