"""One MIDAS table for the whole project.

Reads ``midas_share.parquet`` and ``case_mapping.parquet`` once. A missing
value does not count as a second label. Two different labels stay unresolved
(``None``). ``y_mid`` can still resolve when the y16 labels differ but share
one morphologic group and one y3 class.

**y3 is always derived from y16 via ``Y16_TO_Y3``** (Chiou et al. Fig 1).
The parquet ships a ``y3`` column based on ``midas_path`` prefixes, which
mis-labels Actinic Keratosis as malignant and both SEM classes as other.
That column is ignored on load. Every y16-labeled image keeps a y3
(malignant, benign, or other) — no additional dropout.

``load_midas`` is the image table used by the encoder and the viz. It drops
lesions whose y16 is unresolved. ``by_case`` keeps every case, including those,
so annotation scoring can still use a resolved ``y_mid``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

_SHARED = Path(__file__).resolve().parents[1]
if str(_SHARED) not in sys.path:
    sys.path.insert(0, str(_SHARED))

import config as C  # noqa: E402
from data_engineering.normalize_dx import Y16_TO_Y3, Y16_TO_Y_MID  # noqa: E402

DATA_SHARE = C.DATA_SHARE
IMAGE_ROOT = C.IMAGE_ROOT
MODES = ("dscope", "photo", "combined")
# Columns read from the parquet. y3 is intentionally absent: it is derived
# from y16 via Y16_TO_Y3 (see module docstring).
META = (
    "y16",
    "x_skintype",
    "demo_fitzpatrick_skintype",
    "x_location",
    "patient_id",
)

# All metadata columns on the output tables (META + derived y3).
_OUT_META = (*META, "y3")

_CACHE: dict = {}

_PARQUET = DATA_SHARE / "midas_share.parquet"
_PARQUET_BACKUP = DATA_SHARE / "midas_share_backup.parquet"


def _strip_parquet_y3() -> None:
    """Remove the ``y3`` column from the on-disk parquet if it exists.

    The parquet ships a ``y3`` derived from ``midas_path`` prefixes, which
    mis-labels several classes. To prevent any code from accidentally using
    it, this function saves a one-time backup and rewrites the parquet
    without ``y3``.  Subsequent loads will never see that column.
    """
    if "y3_stripped" in _CACHE:
        return
    if not _PARQUET.is_file():
        _CACHE["y3_stripped"] = True
        return
    try:
        df = pd.read_parquet(_PARQUET)
    except Exception:
        _CACHE["y3_stripped"] = True
        return
    if "y3" not in df.columns:
        _CACHE["y3_stripped"] = True
        return
    # Back up the original (only if no backup exists yet).
    if not _PARQUET_BACKUP.is_file():
        import shutil
        shutil.copy2(_PARQUET, _PARQUET_BACKUP)
        print(f"[midas] backed up parquet with y3 → {_PARQUET_BACKUP.name}")
    # Rewrite without y3.
    df = df.drop(columns=["y3"])
    df.to_parquet(_PARQUET, index=False)
    print(f"[midas] stripped y3 column from {_PARQUET.name}")
    _CACHE["y3_stripped"] = True


_strip_parquet_y3()


def load_midas(mode: str = "dscope") -> pd.DataFrame:
    """Images of one kind that exist on disk, with y16-unresolved lesions removed.

    Remaining missing metadata is the string ``unknown``. The MIDAS class
    ``Unknown`` is a real y16 label and is kept.
    """
    mode = _mode(mode)
    mapping = _mapping()
    mapping = mapping.loc[mapping["image_mode"] == mode].copy()
    df = mapping.merge(_lesions(), on="lesion_id", how="left")
    df["path"] = [str(IMAGE_ROOT / f"{case_id}.jpg") for case_id in df["case_id"]]
    present = [Path(path).is_file() for path in df["path"]]
    missing = len(present) - sum(present)
    if missing:
        print(f"[midas] {missing} {mode} images listed in the mapping are not on disk")
    df = df.loc[present].copy()
    unresolved = df["y16"].isna()
    dropped = int(unresolved.sum())
    df = df.loc[~unresolved].sort_values("case_id").reset_index(drop=True)
    for column in (*_OUT_META, "y_mid"):
        df[column] = df[column].fillna("unknown").astype(str)
    df.attrs["dropped_y16"] = dropped
    return df


def by_case() -> dict:
    """``{case_id: {"y16", "y_mid", "y3"}}``. Unresolved fields are ``None``."""
    if "by_case" in _CACHE:
        return _CACHE["by_case"]
    lesions = _lesions().set_index("lesion_id")
    mapping = _mapping()
    out = {}
    for case_id, lesion_id in zip(mapping["case_id"], mapping["lesion_id"]):
        if lesion_id not in lesions.index:
            out[case_id] = {"y16": None, "y_mid": None, "y3": None}
            continue
        row = lesions.loc[lesion_id]
        out[case_id] = {
            "y16": _py(row["y16"]),
            "y_mid": _py(row["y_mid"]),
            "y3": _py(row["y3"]),
        }
    _CACHE["by_case"] = out
    return out


def _lesions() -> pd.DataFrame:
    if "lesions" in _CACHE:
        return _CACHE["lesions"]
    midas = pd.read_parquet(DATA_SHARE / "midas_share.parquet", columns=["lesion_id", *META])

    # Derive y3 from y16 (paper-consistent, Chiou et al. Fig 1).
    # The parquet's own y3 column uses midas_path prefixes, which mis-labels
    # Actinic Keratosis as malignant and both SEM classes as other.
    midas["y3"] = midas["y16"].map(Y16_TO_Y3)

    rows = []
    for lesion_id, group in midas.groupby("lesion_id", sort=False):
        y3_derived = _one(group["y3"])
        rows.append({
            "lesion_id": lesion_id,
            "y16": _one(group["y16"]),
            "y3": y3_derived,
            "y_mid": _y_mid(group["y16"], group["y3"]),
            "x_skintype": _one(group["x_skintype"]),
            "demo_fitzpatrick_skintype": _one(group["demo_fitzpatrick_skintype"]),
            "x_location": _one(group["x_location"]),
            "patient_id": _one(group["patient_id"]),
        })
    frame = pd.DataFrame(rows)
    _CACHE["lesions"] = frame
    return frame


def _mapping() -> pd.DataFrame:
    if "mapping" not in _CACHE:
        _CACHE["mapping"] = pd.read_parquet(
            DATA_SHARE / "case_mapping.parquet",
            columns=["case_id", "lesion_id", "image_mode"],
        )
    return _CACHE["mapping"]


def _one(values: pd.Series):
    """The single non-missing value, or None when the rows disagree or are blank."""
    kept = values.dropna()
    unique = kept.unique()
    if len(unique) != 1:
        return None
    return unique[0]


def _y_mid(y16s: pd.Series, y3s: pd.Series):
    """Shared morphologic group. Missing y16 rows do not create a second group.

    *y3s* is the paper-derived series (from Y16_TO_Y3), not the parquet column.
    """
    groups = set()
    for value in y16s.dropna():
        if isinstance(value, str):
            groups.add(Y16_TO_Y_MID.get(value))
    y3_values = {value for value in y3s.dropna().unique().tolist() if isinstance(value, str)}
    if len(groups) == 1 and None not in groups and len(y3_values) <= 1:
        return next(iter(groups))
    return None


def _py(value):
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    return value


def _mode(mode: str) -> str:
    mode = str(mode or "").strip().lower()
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    return mode
