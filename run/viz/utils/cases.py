"""One row per lesion image, joined to the MIDAS metadata used for coloring.

The MIDAS table comes from ``data_norm/midas``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from .paths import REPO

_DATA_NORM = str(REPO / "data_norm")
_SHARED = str(REPO / "edit_vlm" / "edit" / "shared")
for _p in (_DATA_NORM, _SHARED):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config as C  # noqa: E402
from data_norm.midas import MIDASDataset  # noqa: E402
from data_norm.midas._parquet import MODES  # noqa: E402

_ds = MIDASDataset(C.DATA_SHARE, C.IMAGE_ROOT)


def load_midas(mode: str = "dscope"):
    return _ds.load_images(mode)

META = (
    "y16",
    "y3",
    "x_skintype",
    "demo_fitzpatrick_skintype",
    "x_location",
    "patient_id",
)


def cases(mode: str) -> pd.DataFrame:
    """Images of one kind, with diagnosis and the likely confounders.

    ``mode`` is ``dscope``, ``photo``, or ``combined``. Lesions whose y16
    labels disagree are omitted. Other missing metadata is ``unknown``.
    """
    df = load_midas(mode)
    dropped = int(df.attrs.get("dropped_y16", 0))
    df = _join_ai_labels(df)
    msg = f"[cases] {len(df)} {mode} images, {df['y16'].nunique()} y16, {df['y_mid'].nunique()} y_mid"
    if dropped:
        msg += f" ({dropped} y16-unknown dropped)"
    print(msg)
    return df


_AI_LABELS_DIR = REPO / "edit_encoder" / "edit" / "unlearn" / "label_spurious" / "ai_labels"


_EXCLUDE_MODELS = ("opus48",)

# Old pixel-based columns superseded by VLM labels (e.g. ``hair`` →
# ``hair_dense_gpt54``).  Kept in the CSV for backwards compatibility but
# hidden from the viz color dropdown.
_EXCLUDE_COLUMNS = {"hair"}


def _label_columns(table: pd.DataFrame) -> list[str]:
    """Discrete label columns (binary or 3-class). Continuous scores stay out."""
    keep = []
    for column in table.columns:
        if column == "case_id" or column.endswith(("_score", "_density")):
            continue
        if column in _EXCLUDE_COLUMNS:
            continue
        values = set(pd.to_numeric(table[column], errors="coerce").dropna().unique())
        if values and values <= {-1.0, 0.0, 1.0, 2.0}:
            keep.append(column)
    return keep


# backward compat
_binary_columns = _label_columns


def _discover_ai_columns() -> dict[str, str]:
    """Scan AI label CSVs at import time to register binary columns."""
    cols: dict[str, str] = {}
    if not _AI_LABELS_DIR.is_dir():
        return cols
    for csv in sorted(_AI_LABELS_DIR.glob("spurious_labels_*.csv")):
        stem = csv.stem.removeprefix("spurious_labels_")
        if stem in _EXCLUDE_MODELS:
            continue
        for column in _binary_columns(pd.read_csv(csv)):
            cols.setdefault(column, column.replace("_", " "))
    return cols


AI_LABEL_COLUMNS: dict[str, str] = _discover_ai_columns()


def _join_ai_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Left-join any ``ai_labels/spurious_labels_*.csv`` onto the frame."""
    if not _AI_LABELS_DIR.is_dir():
        return df
    for csv in sorted(_AI_LABELS_DIR.glob("spurious_labels_*.csv")):
        stem = csv.stem.removeprefix("spurious_labels_")
        if stem in _EXCLUDE_MODELS:
            continue
        labels = pd.read_csv(csv)
        labels["case_id"] = labels["case_id"].astype(str)
        label_cols = [
            c for c in _label_columns(labels)
            if c in AI_LABEL_COLUMNS and c not in df.columns
        ]
        if not label_cols:
            continue
        for col in label_cols:
            vals = set(pd.to_numeric(labels[col], errors="coerce").dropna().unique())
            if vals <= {-1.0, 0.0, 1.0}:
                labels[col] = labels[col].map({1: "yes", 0: "no"}).fillna("unknown")
            else:
                labels[col] = labels[col].map(
                    {0: "none", 1: "peripheral", 2: "overlay"}
                ).fillna("unknown")
        keep = ["case_id"] + label_cols
        df = df.merge(labels[keep], on="case_id", how="left")
        for col in label_cols:
            df[col] = df[col].fillna("unknown")
    return df


def _mode(mode: str) -> str:
    mode = (mode or "").strip().lower()
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    return mode
