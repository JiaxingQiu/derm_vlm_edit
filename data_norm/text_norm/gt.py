"""Load MIDAS ground truth keyed by annotation case_id.

The table itself lives in ``edit_vlm/edit/shared/data_engineering/midas.py``.
These functions keep the dict shape the annotator notebooks already call.
"""

from __future__ import annotations

import sys
from pathlib import Path

EDIT_SHARED = Path(__file__).resolve().parents[2] / "edit_vlm" / "edit" / "shared"
if str(EDIT_SHARED) not in sys.path:
    sys.path.insert(0, str(EDIT_SHARED))

from data_engineering.midas import by_case  # noqa: E402


def load() -> dict[str, str | None]:
    """Return {case_id: y16}. None when the lesion's y16 labels disagree."""
    return {case_id: row["y16"] for case_id, row in by_case().items()}


def load_y3() -> dict[str, str | None]:
    """Return {case_id: y3}. None when the lesion's y3 labels disagree."""
    return {case_id: row["y3"] for case_id, row in by_case().items()}


def load_y_mid() -> dict[str, str | None]:
    """Return {case_id: y_mid}. None when y_mid or y3 disagrees.

    y16 labels that share one morphologic group and one y3 class still resolve.
    A blank y16 row next to one real label does not block that label.
    """
    return {case_id: row["y_mid"] for case_id, row in by_case().items()}
