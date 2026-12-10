"""Load MIDAS ground truth keyed by annotation case_id."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SHARED = Path(__file__).resolve().parents[1] / "shared"
if str(SHARED) not in sys.path:
    sys.path.insert(0, str(SHARED))
EDIT_SHARED = Path(__file__).resolve().parents[1] / "editing" / "shared"
if str(EDIT_SHARED) not in sys.path:
    sys.path.insert(0, str(EDIT_SHARED))

import config as C  # noqa: E402

DATA_SHARE = C.MIDAS_DICT.resolve().parent


def _by_case(column: str) -> dict[str, str | None]:
    """Return {case_id: label}. None when the lesion's images disagree."""
    midas = pd.read_parquet(DATA_SHARE / "midas_share.parquet", columns=["lesion_id", column])
    mapping = pd.read_parquet(DATA_SHARE / "case_mapping.parquet", columns=["case_id", "lesion_id"])
    per_lesion: dict[str, set] = {}
    for lid, label in zip(midas["lesion_id"], midas[column]):
        per_lesion.setdefault(lid, set()).add(label)
    resolved = {k: next(iter(v)) if len(v) == 1 else None for k, v in per_lesion.items()}
    return {cid: resolved.get(lid) for cid, lid in zip(mapping["case_id"], mapping["lesion_id"])}


def load() -> dict[str, str | None]:
    """Return {case_id: y16}. None when the lesion has conflicting labels."""
    return _by_case("y16")


def load_y3() -> dict[str, str | None]:
    """Return {case_id: y3}. None when the lesion has conflicting y3 labels."""
    return _by_case("y3")


def load_y_mid() -> dict[str, str | None]:
    """Return {case_id: y_mid}, collapsed from each image's y16.

    A lesion whose images land in different y_mid classes is None, as is a mix of
    a real label and a missing one. Images that disagree on y16 but share both a
    y_mid class and a y3 class (actinic keratosis versus SCC in situ) keep that
    y_mid. A y_mid agreement that crosses y3, such as Other Benign versus Other
    Malignant, stays None. The MIDAS class ``Unknown`` collapses to ``Other``.
    """
    from data_engineering.normalize_dx import Y16_TO_Y_MID

    midas = pd.read_parquet(DATA_SHARE / "midas_share.parquet", columns=["lesion_id", "y16", "y3"])
    mapping = pd.read_parquet(DATA_SHARE / "case_mapping.parquet", columns=["case_id", "lesion_id"])
    per_lesion: dict[str, dict[str, set]] = {}
    for lid, y16, y3 in zip(midas["lesion_id"], midas["y16"], midas["y3"]):
        slot = per_lesion.setdefault(lid, {"y_mid": set(), "y3": set()})
        slot["y_mid"].add(Y16_TO_Y_MID.get(y16) if isinstance(y16, str) else None)
        slot["y3"].add(y3 if isinstance(y3, str) else None)
    resolved = {}
    for lid, slot in per_lesion.items():
        mids = slot["y_mid"]
        y3s = {label for label in slot["y3"] if label is not None}
        if len(mids) == 1 and None not in mids and len(y3s) <= 1:
            resolved[lid] = next(iter(mids))
        else:
            resolved[lid] = None
    return {cid: resolved.get(lid) for cid, lid in zip(mapping["case_id"], mapping["lesion_id"])}
