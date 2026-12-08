"""One row per lesion image, joined to the MIDAS metadata used for coloring."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

from .paths import REPO

MODES = ("dscope", "photo", "combined")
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

    ``mode`` is ``dscope``, ``photo``, or ``combined``. A lesion whose
    metadata disagrees across MIDAS rows is labeled ``unknown``.
    """
    mode = _mode(mode)
    image_root, data_share = _roots()
    mapping = pd.read_parquet(
        data_share / "case_mapping.parquet",
        columns=["case_id", "lesion_id", "image_mode"],
    )
    mapping = mapping.loc[mapping["image_mode"] == mode].copy()
    df = mapping.merge(_meta(data_share), on="lesion_id", how="left")
    df["path"] = [str(image_root / f"{case_id}.jpg") for case_id in df["case_id"]]
    present = [Path(path).is_file() for path in df["path"]]
    missing = len(present) - sum(present)
    if missing:
        print(f"[cases] {missing} {mode} images listed in the mapping are not on disk")
    df = df.loc[present].sort_values("case_id").reset_index(drop=True)
    for column in META:
        df[column] = df[column].fillna("unknown").astype(str)
    df = _join_ai_labels(df)
    print(f"[cases] {len(df)} {mode} images, {df['y16'].nunique()} diagnoses")
    return df


_AI_LABELS_DIR = REPO / "edit_encoder" / "unlearn" / "label_spurious" / "ai_labels"


_SCORE_SUFFIXES = ("_score",)


_EXCLUDE_MODELS = ("opus48",)


def _discover_ai_columns() -> dict[str, str]:
    """Scan AI label CSV headers at import time to register binary columns."""
    cols: dict[str, str] = {}
    if not _AI_LABELS_DIR.is_dir():
        return cols
    for csv in sorted(_AI_LABELS_DIR.glob("spurious_labels_*.csv")):
        # Skip excluded models
        stem = csv.stem.removeprefix("spurious_labels_")
        if stem in _EXCLUDE_MODELS:
            continue
        header = pd.read_csv(csv, nrows=0)
        for c in header.columns:
            if c == "case_id" or c.endswith(_SCORE_SUFFIXES):
                continue
            if c not in cols:
                cols[c] = c.replace("_", " ")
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
        # Only take binary columns that aren't already in df
        binary_cols = [
            c for c in labels.columns
            if c in AI_LABEL_COLUMNS and c not in df.columns
        ]
        if not binary_cols:
            continue
        for col in binary_cols:
            labels[col] = labels[col].map({1: "yes", 0: "no"}).fillna("unknown")
        keep = ["case_id"] + binary_cols
        df = df.merge(labels[keep], on="case_id", how="left")
        for col in binary_cols:
            df[col] = df[col].fillna("unknown")
    return df


def _mode(mode: str) -> str:
    mode = (mode or "").strip().lower()
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    return mode


def _roots():
    path = REPO / "editing" / "shared" / "config.py"
    spec = importlib.util.spec_from_file_location("dermedit_shared_config", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.IMAGE_ROOT, module.MIDAS_DICT.resolve().parent


def _meta(data_share) -> pd.DataFrame:
    midas = pd.read_parquet(data_share / "midas_share.parquet", columns=["lesion_id", *META])

    def one(values: pd.Series) -> str:
        labels = {str(value) for value in values.dropna().unique()}
        if len(labels) == 1:
            return next(iter(labels))
        return "unknown"

    return midas.groupby("lesion_id", as_index=False)[list(META)].agg(one)
