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
    print(f"[cases] {len(df)} {mode} images, {df['y16'].nunique()} diagnoses")
    return df[["case_id", "lesion_id", "image_mode", "path", *META]]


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
