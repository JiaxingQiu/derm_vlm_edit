"""Physician top-1 from an annotation-export row.

`diagnosis_order` is the physician's ranking of the model's three slots.
The text that remains in a slot is the written correction when that slot is
marked incorrect, and the model's original name otherwise.
The physician's top-1 is the text left in the slot they ranked first.

A review changed the top-1 when that slot is not slot 1, or when slot 1
itself was replaced.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "edit_vlm" / "edit" / "shared"))

import config as C  # noqa: E402
from reviews import _blank, _order, parse_review, rank  # noqa: E402

ANNOTATIONS_CSV = C.ANNOTATIONS_CSV
INCLUDE_USERS = C.DERM_EDIT_ROOT / "data" / "include_users.json"
_INCLUDED = json.loads(INCLUDE_USERS.read_text())
ANNOTATORS = tuple(user["login_id"] for user in _INCLUDED)
SHORT_NAME = {user["login_id"]: user["name"].split()[0].rstrip(",") for user in _INCLUDED}
MODELS = ("DermatoLlama", "GPT-5.3", "MedGemma")


def slot_text(row, slot: int) -> str:
    """Final text in one slot: the correction if the physician replaced it."""
    return parse_review(row).slots[int(slot) - 1].human_dx


def physician_top1(row) -> tuple[str, int, str]:
    """Return (text, slot ranked first, edit type)."""
    resolved = rank(parse_review(row), 1)
    return resolved["human_dx"], resolved["human_slot"], resolved["edit_type"]


def load_annotations(path: Path = ANNOTATIONS_CSV, users=ANNOTATORS, models=MODELS) -> pd.DataFrame:
    """Completed reviews for the included users and models, with the resolved top-1.

    `users` defaults to `data/include_users.json`. `models` defaults to
    DermatoLlama, GPT-5.3, and MedGemma.
    """
    raw = pd.read_csv(path)
    raw = raw[raw["marked_complete"].astype(str) == "True"].copy()
    raw = raw[raw["login_id"].isin(users) & raw["model"].isin(models)].copy()
    resolved = [physician_top1(row) for row in raw.to_dict("records")]
    raw["physician_top1"] = [text for text, _, _ in resolved]
    raw["top_slot"] = [slot for _, slot, _ in resolved]
    raw["edit_type"] = [kind for _, _, kind in resolved]
    raw["changed"] = raw["edit_type"] != "unchanged"
    raw["model_top1"] = raw["diag_1_name"].map(_blank)
    return raw
