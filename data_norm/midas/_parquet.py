"""Parquet loading and y3 enforcement for the MIDAS dataset.

**y3 is always derived from y16 via ``Y16_TO_Y3``** (Chiou et al. Fig 1).
The parquet ships a ``y3`` column based on ``midas_path`` prefixes, which
mis-labels Actinic Keratosis as malignant and both SEM classes as other.
That column is stripped on first load.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..text_norm.taxonomy import Y16_TO_Y3, Y16_TO_Y_MID

MODES = ("dscope", "photo", "combined")

META = (
    "y16",
    "x_skintype",
    "demo_fitzpatrick_skintype",
    "x_location",
    "patient_id",
)

_OUT_META = (*META, "y3")
_BAD_COLS = {"y3", "text_y3"}


class _ParquetStore:
    """Lazy-loading cache for the two MIDAS parquets."""

    def __init__(self, data_share: Path, image_root: Path):
        self.data_share = Path(data_share)
        self.image_root = Path(image_root)
        self._parquet = self.data_share / "midas_share.parquet"
        self._backup = self.data_share / "midas_share_backup.parquet"
        self._cache: dict = {}
        self._strip_bad_y3()

    def _strip_bad_y3(self) -> None:
        if not self._parquet.is_file():
            return
        try:
            df = pd.read_parquet(self._parquet)
        except Exception:
            return
        to_drop = _BAD_COLS & set(df.columns)
        if not to_drop:
            return
        if not self._backup.is_file():
            import shutil
            shutil.copy2(self._parquet, self._backup)
            print(f"[midas] backed up original parquet → {self._backup.name}")
        df = df.drop(columns=list(to_drop))
        df.to_parquet(self._parquet, index=False)
        print(f"[midas] stripped {to_drop} from {self._parquet.name}")

    def mapping(self) -> pd.DataFrame:
        if "mapping" not in self._cache:
            self._cache["mapping"] = pd.read_parquet(
                self.data_share / "case_mapping.parquet",
                columns=["case_id", "lesion_id", "image_mode"],
            )
        return self._cache["mapping"]

    def lesions(self) -> pd.DataFrame:
        if "lesions" in self._cache:
            return self._cache["lesions"]
        midas = pd.read_parquet(
            self.data_share / "midas_share.parquet",
            columns=["lesion_id", *META],
        )
        midas["y3"] = midas["y16"].map(Y16_TO_Y3)
        rows = []
        for lesion_id, group in midas.groupby("lesion_id", sort=False):
            rows.append({
                "lesion_id": lesion_id,
                "y16": _one(group["y16"]),
                "y3": _one(group["y3"]),
                "y_mid": _y_mid(group["y16"], group["y3"]),
                "x_skintype": _one(group["x_skintype"]),
                "demo_fitzpatrick_skintype": _one(group["demo_fitzpatrick_skintype"]),
                "x_location": _one(group["x_location"]),
                "patient_id": _one(group["patient_id"]),
            })
        frame = pd.DataFrame(rows)
        self._cache["lesions"] = frame
        return frame

    def load_images(self, mode: str = "dscope") -> pd.DataFrame:
        """Images of one kind on disk, y16-unresolved lesions removed."""
        mode = _check_mode(mode)
        mapping = self.mapping()
        mapping = mapping.loc[mapping["image_mode"] == mode].copy()
        df = mapping.merge(self.lesions(), on="lesion_id", how="left")
        df["path"] = [str(self.image_root / f"{cid}.jpg") for cid in df["case_id"]]
        present = [Path(p).is_file() for p in df["path"]]
        missing = len(present) - sum(present)
        if missing:
            print(f"[midas] {missing} {mode} images listed in the mapping are not on disk")
        df = df.loc[present].copy()
        unresolved = df["y16"].isna()
        dropped = int(unresolved.sum())
        df = df.loc[~unresolved].sort_values("case_id").reset_index(drop=True)
        for col in (*_OUT_META, "y_mid"):
            df[col] = df[col].fillna("unknown").astype(str)
        df.attrs["dropped_y16"] = dropped
        return df

    def by_case(self) -> dict:
        """``{case_id: {"y16", "y_mid", "y3"}}``. Unresolved fields are ``None``."""
        if "by_case" in self._cache:
            return self._cache["by_case"]
        lesions = self.lesions().set_index("lesion_id")
        mapping = self.mapping()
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
        self._cache["by_case"] = out
        return out


def _one(values: pd.Series):
    kept = values.dropna()
    unique = kept.unique()
    if len(unique) != 1:
        return None
    return unique[0]


def _y_mid(y16s: pd.Series, y3s: pd.Series):
    groups = set()
    for value in y16s.dropna():
        if isinstance(value, str):
            groups.add(Y16_TO_Y_MID.get(value))
    y3_values = {v for v in y3s.dropna().unique().tolist() if isinstance(v, str)}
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


def _check_mode(mode: str) -> str:
    mode = str(mode or "").strip().lower()
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    return mode
