"""Human annotation reviews.

Usage::

    from reviews import AnnotationExport

    export = AnnotationExport("/path/to/annotations_exports.csv",
                              users_json="/path/to/include_users.json")

    export.reviews()          # list[Review]
    export.records()          # list[AnnotationRecord]
    export.annotations()      # DataFrame with physician_top1, edit_type, etc.
    export.physician_top1(row)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import pandas as pd

from ._parsing import (
    Review,
    Slot,
    _blank,
    load_reviews,
    parse_review,
    rank,
)
from ._records import (
    AnnotationRecord,
    ReasoningLine,
    filter_records,
    load_records,
    reconstruct_reasoning,
)


class AnnotationExport:
    """One annotation CSV, bound to a file and a set of users/models."""

    MODELS = ("DermatoLlama", "GPT-5.3", "MedGemma")

    def __init__(
        self,
        csv_path,
        users_json=None,
        users=None,
        models=None,
    ):
        self.csv_path = Path(csv_path)
        if users is not None:
            self.annotators = tuple(users)
            self.short_name = {}
        elif users_json is not None:
            included = json.loads(Path(users_json).read_text())
            self.annotators = tuple(u["login_id"] for u in included)
            self.short_name = {
                u["login_id"]: u["name"].split()[0].rstrip(",") for u in included
            }
        else:
            self.annotators = ()
            self.short_name = {}
        self.models = tuple(models or self.MODELS)

    # ── Public API ───────────────────────────────────────────────────

    def reviews(self, rows=None) -> list[Review]:
        """Parse rows into ``Review`` objects. Loads CSV if rows is None."""
        if rows is None:
            raw = pd.read_csv(self.csv_path)
            raw = raw[raw["marked_complete"].astype(str) == "True"]
            rows = raw.to_dict("records")
        return load_reviews(rows)

    def records(self, users=None, models=None) -> List[AnnotationRecord]:
        return load_records(
            self.csv_path,
            users=users or self.annotators or None,
            models=models or self.models or None,
        )

    def annotations(self, users=None, models=None) -> pd.DataFrame:
        """Completed reviews with resolved physician top-1."""
        u = users or self.annotators
        m = models or self.models
        raw = pd.read_csv(self.csv_path)
        raw = raw[raw["marked_complete"].astype(str) == "True"].copy()
        if u:
            raw = raw[raw["login_id"].isin(u)].copy()
        if m:
            raw = raw[raw["model"].isin(m)].copy()
        resolved = [self.physician_top1(row) for row in raw.to_dict("records")]
        raw["physician_top1"] = [t for t, _, _ in resolved]
        raw["top_slot"] = [s for _, s, _ in resolved]
        raw["edit_type"] = [k for _, _, k in resolved]
        raw["changed"] = raw["edit_type"] != "unchanged"
        raw["model_top1"] = raw["diag_1_name"].map(_blank)
        return raw

    @staticmethod
    def physician_top1(row) -> tuple[str, int, str]:
        resolved = rank(parse_review(row), 1)
        return resolved["human_dx"], resolved["human_slot"], resolved["edit_type"]

    @staticmethod
    def slot_text(row, slot: int) -> str:
        return parse_review(row).slots[int(slot) - 1].human_dx
