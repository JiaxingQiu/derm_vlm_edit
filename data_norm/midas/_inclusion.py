"""Lesion inclusion criteria and STROBE counts.

Filter pipeline::

    1,290  MIDAS paper (Chiou et al., NEJM AI 2025)        [hard-coded]
    1,181  publicly released (on-disk parquet)              [derived]
    1,031  paired clinical + dermoscopy (combined image)    [derived]
      949  biopsy-confirmed analysis cohort                 [derived]
"""

from __future__ import annotations

from typing import NamedTuple

import pandas as pd

from ..text_norm.taxonomy import Y16_TO_Y3, Y16_TO_Y_MID

PAPER_LESIONS = 1_290
PAPER_IMAGES = 3_830


class ExclusionCounts(NamedTuple):
    n_lesions: int
    n_images: int


class InclusionSummary(NamedTuple):
    paper_lesions: int
    paper_images: int
    released_lesions: int
    released_images: int
    not_released: ExclusionCounts
    paired_lesions: int
    paired_images: int
    exc_dscope_only: ExclusionCounts
    exc_photo_only: ExclusionCounts
    exc_neither: ExclusionCounts
    analysis_lesions: int
    analysis_images: int
    exc_no_biopsy: ExclusionCounts


class _InclusionFilter:
    """Cohort filters over a ``_ParquetStore``."""

    def __init__(self, store):
        self._store = store
        self._cache: dict = {}

    def released_lesions(self) -> frozenset:
        return frozenset(self._store.mapping()["lesion_id"].unique())

    def released_case_ids(self) -> frozenset:
        return frozenset(self._store.mapping()["case_id"].unique())

    def paired_lesions(self) -> frozenset:
        if "paired" not in self._cache:
            mods = self._store.mapping().groupby("lesion_id")["image_mode"].apply(set)
            self._cache["paired"] = frozenset(
                mods[mods.apply(lambda s: "combined" in s)].index
            )
        return self._cache["paired"]

    def paired_case_ids(self) -> frozenset:
        m = self._store.mapping()
        return frozenset(m.loc[m["image_mode"] == "combined", "case_id"])

    def biopsy_lesions(self) -> frozenset:
        if "biopsy" not in self._cache:
            df = pd.read_parquet(
                self._store.data_share / "midas_share.parquet",
                columns=["lesion_id", "y16"],
            )
            has_y16 = df.groupby("lesion_id")["y16"].apply(lambda s: s.notna().any())
            self._cache["biopsy"] = frozenset(has_y16[has_y16].index)
        return self._cache["biopsy"]

    def analysis_lesions(self) -> frozenset:
        return self.paired_lesions() & self.biopsy_lesions()

    def analysis_case_ids(self) -> frozenset:
        a_lids = self.analysis_lesions()
        m = self._store.mapping()
        return frozenset(
            m.loc[(m["image_mode"] == "combined") & (m["lesion_id"].isin(a_lids)), "case_id"]
        )

    def inclusion_summary(self) -> InclusionSummary:
        mapping = self._store.mapping()
        raw_y16 = pd.read_parquet(
            self._store.data_share / "midas_share.parquet",
            columns=["lesion_id", "y16"],
        )

        n_released_lesions = mapping["lesion_id"].nunique()
        n_released_images = len(mapping)

        mods = mapping.groupby("lesion_id")["image_mode"].apply(set)
        has_combined = mods.apply(lambda s: "combined" in s)
        not_combined = mods[~has_combined]

        dscope_only = not_combined.apply(lambda s: "dscope" in s and "photo" not in s)
        photo_only = not_combined.apply(lambda s: "photo" in s and "dscope" not in s)
        neither = not_combined.apply(lambda s: "photo" not in s and "dscope" not in s)

        exc_rows = mapping[mapping["lesion_id"].isin(not_combined.index)]

        def _img_count(mask: pd.Series) -> int:
            lids = set(mask[mask].index)
            return len(exc_rows[exc_rows["lesion_id"].isin(lids)])

        paired_lids = set(has_combined[has_combined].index)
        paired_rows = mapping[mapping["lesion_id"].isin(paired_lids)]

        has_y16 = raw_y16.groupby("lesion_id")["y16"].apply(lambda s: s.notna().any())
        biopsy_lids = set(has_y16[has_y16].index)
        analysis_lids = paired_lids & biopsy_lids
        analysis_rows = mapping[mapping["lesion_id"].isin(analysis_lids)]
        no_biopsy_lids = paired_lids - biopsy_lids
        no_biopsy_rows = mapping[mapping["lesion_id"].isin(no_biopsy_lids)]

        return InclusionSummary(
            paper_lesions=PAPER_LESIONS,
            paper_images=PAPER_IMAGES,
            released_lesions=n_released_lesions,
            released_images=n_released_images,
            not_released=ExclusionCounts(
                PAPER_LESIONS - n_released_lesions,
                PAPER_IMAGES - n_released_images,
            ),
            paired_lesions=len(paired_lids),
            paired_images=len(paired_rows),
            exc_dscope_only=ExclusionCounts(int(dscope_only.sum()), _img_count(dscope_only)),
            exc_photo_only=ExclusionCounts(int(photo_only.sum()), _img_count(photo_only)),
            exc_neither=ExclusionCounts(int(neither.sum()), _img_count(neither)),
            analysis_lesions=len(analysis_lids),
            analysis_images=len(analysis_rows),
            exc_no_biopsy=ExclusionCounts(len(no_biopsy_lids), len(no_biopsy_rows)),
        )

    def label_breakdown(self) -> dict:
        mapping = self._store.mapping()
        raw_y16 = pd.read_parquet(
            self._store.data_share / "midas_share.parquet",
            columns=["lesion_id", "y16"],
        )
        a_lids = self.analysis_lesions()
        a_rows = raw_y16[raw_y16["lesion_id"].isin(a_lids)].dropna(subset=["y16"]).copy()
        a_rows["y3"] = a_rows["y16"].map(Y16_TO_Y3)
        a_rows["y_mid"] = a_rows["y16"].map(Y16_TO_Y_MID)
        a_les = a_rows.drop_duplicates("lesion_id")
        return {
            "y16_lesions": a_les["y16"].value_counts().to_dict(),
            "y16_images": a_rows["y16"].value_counts().to_dict(),
            "y3_lesions": a_les["y3"].value_counts().to_dict(),
            "y3_images": a_rows["y3"].value_counts().to_dict(),
            "ymid_lesions": a_les["y_mid"].value_counts().to_dict(),
            "ymid_images": a_rows["y_mid"].value_counts().to_dict(),
        }
