"""One row per lesion image, joined to the MIDAS metadata used for coloring."""

from __future__ import annotations

import importlib.util
import sys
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
    for column in (*META, "y_mid"):
        df[column] = df[column].fillna("unknown").astype(str)
    # Drop images whose y16 diagnosis is unresolved (MIDAS rows disagree).
    # These are excluded from the split, training, and scoring anyway.
    n_before = len(df)
    df = df.loc[df["y16"].astype(str) != "unknown"].reset_index(drop=True)
    dropped = n_before - len(df)
    df = _join_ai_labels(df)
    msg = f"[cases] {len(df)} {mode} images, {df['y16'].nunique()} y16, {df['y_mid'].nunique()} y_mid"
    if dropped:
        msg += f" ({dropped} y16-unknown dropped)"
    print(msg)
    return df


_AI_LABELS_DIR = REPO / "edit_encoder" / "unlearn" / "label_spurious" / "ai_labels"


_EXCLUDE_MODELS = ("opus48",)


def _binary_columns(table: pd.DataFrame) -> list[str]:
    """Yes/no label columns. Continuous scores stay out of the color menu."""
    keep = []
    for column in table.columns:
        if column == "case_id" or column.endswith(("_score", "_density")):
            continue
        values = set(pd.to_numeric(table[column], errors="coerce").dropna().unique())
        if values and values <= {-1.0, 0.0, 1.0}:
            keep.append(column)
    return keep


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
        binary_cols = [
            c for c in _binary_columns(labels)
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


def _ymid_map() -> dict[str, str]:
    """y16 -> y_mid from the project taxonomy. Loaded once."""
    global _Y16_TO_Y_MID
    if _Y16_TO_Y_MID is None:
        path = REPO / "editing" / "shared" / "data_engineering" / "normalize_dx.py"
        spec = importlib.util.spec_from_file_location("derm_normalize_dx", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _Y16_TO_Y_MID = module.Y16_TO_Y_MID
    return _Y16_TO_Y_MID


_Y16_TO_Y_MID: dict[str, str] | None = None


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
    # y16 may disagree inside one y_mid class. Keep that class only when y3 also agrees,
    # so Other Benign versus Other Malignant stays unresolved.
    ymid = _ymid_map()
    midas["y_mid_raw"] = midas["y16"].map(ymid)

    def one(values: pd.Series) -> str:
        labels = {str(value) for value in values.dropna().unique()}
        if len(labels) == 1:
            return next(iter(labels))
        return "unknown"

    def sole(values: pd.Series) -> str:
        labels = [value for value in values.dropna().unique().tolist() if isinstance(value, str)]
        return labels[0] if len(labels) == 1 else "unknown"

    collapsed = midas.groupby("lesion_id", as_index=False)[list(META)].agg(one)
    grain = midas.groupby("lesion_id", as_index=False).agg(
        y_mid=("y_mid_raw", sole),
        y3_ok=("y3", lambda values: values.dropna().nunique() <= 1),
    )
    grain.loc[~grain["y3_ok"], "y_mid"] = "unknown"
    return collapsed.merge(grain[["lesion_id", "y_mid"]], on="lesion_id", how="left")
