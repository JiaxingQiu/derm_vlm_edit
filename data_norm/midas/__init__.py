"""MIDAS dataset: ground truth, inclusion criteria, and STROBE diagram.

Usage::

    from midas import MIDASDataset

    ds = MIDASDataset("/path/to/data_share", "/path/to/images")

    ds.load_images("combined")        # DataFrame of images on disk
    ds.by_case()                      # {case_id: {y16, y_mid, y3}}
    ds.gt()                           # {case_id: y16}

    ds.analysis_lesions()             # frozenset of biopsy + paired lesion ids
    ds.inclusion_summary()            # InclusionSummary namedtuple

    ds.strobe_flow(show_breakdown=True)  # matplotlib Figure
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from ._parquet import _ParquetStore, MODES, META
from ._inclusion import (
    _InclusionFilter,
    ExclusionCounts,
    InclusionSummary,
    PAPER_LESIONS,
    PAPER_IMAGES,
)
from ._strobe import strobe_flow as _strobe_flow


class MIDASDataset:
    """One MIDAS dataset instance, bound to a data directory."""

    def __init__(self, data_share, image_root=None):
        data_share = Path(data_share)
        if image_root is None:
            image_root = data_share.parent / "results" / "images"
        self._store = _ParquetStore(data_share, image_root)
        self._incl = _InclusionFilter(self._store)

    # ── Parquet / ground truth ───────────────────────────────────────

    def load_images(self, mode: str = "dscope"):
        """Images of one kind on disk, y16-unresolved lesions removed."""
        return self._store.load_images(mode)

    def by_case(self) -> dict:
        """``{case_id: {"y16", "y_mid", "y3"}}``."""
        return self._store.by_case()

    def gt(self) -> dict:
        """``{case_id: y16}``."""
        return {cid: row["y16"] for cid, row in self.by_case().items()}

    def gt_y3(self) -> dict:
        """``{case_id: y3}``, derived from y16."""
        return {cid: row["y3"] for cid, row in self.by_case().items()}

    def gt_y_mid(self) -> dict:
        """``{case_id: y_mid}``, derived from y16."""
        return {cid: row["y_mid"] for cid, row in self.by_case().items()}

    # ── Inclusion criteria ───────────────────────────────────────────

    def released_lesions(self) -> frozenset:
        return self._incl.released_lesions()

    def released_case_ids(self) -> frozenset:
        return self._incl.released_case_ids()

    def paired_lesions(self) -> frozenset:
        return self._incl.paired_lesions()

    def paired_case_ids(self) -> frozenset:
        return self._incl.paired_case_ids()

    def biopsy_lesions(self) -> frozenset:
        return self._incl.biopsy_lesions()

    def analysis_lesions(self) -> frozenset:
        return self._incl.analysis_lesions()

    def analysis_case_ids(self) -> frozenset:
        return self._incl.analysis_case_ids()

    def inclusion_summary(self) -> InclusionSummary:
        return self._incl.inclusion_summary()

    def label_breakdown(self) -> dict:
        return self._incl.label_breakdown()

    # ── STROBE diagram ───────────────────────────────────────────────

    def strobe_flow(self, *, show_breakdown: bool = False) -> plt.Figure:
        return _strobe_flow(
            self.inclusion_summary(),
            self.label_breakdown if show_breakdown else None,
            show_breakdown=show_breakdown,
        )
