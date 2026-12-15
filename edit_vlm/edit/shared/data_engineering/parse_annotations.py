"""Parse the annotation export into structured human-ground-truth records.

Thin wrapper: the actual CSV-to-DataFrame parsing and physician-top-1
resolution lives in ``data_norm/text_norm/extract.py`` (the notebook's
battle-tested code).  This module re-exports a per-row dataclass
(``AnnotationRecord``) that the editing pipeline consumes, delegating
all edit-detection logic to ``extract``.

The per-line reasoning edits live in ``reasoning_1`` as a JSON list of
{original, edited, edits_made}.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

# Make data_norm/text_norm importable
_TEXT_NORM = Path(__file__).resolve().parents[4] / "data_norm" / "text_norm"
if str(_TEXT_NORM) not in sys.path:
    sys.path.insert(0, str(_TEXT_NORM))

import extract as _EX  # noqa: E402  — the notebook's canonical extract module


@dataclass
class ReasoningLine:
    original: str
    edited: str
    edits_made: bool


@dataclass
class AnnotationRecord:
    login_id: str
    case_id: str
    model: str
    marked_complete: bool

    model_top1: str                 # diag_1_name (model's original #1)
    human_top1: str                 # resolved physician top-1 (reorder + replacement)
    is_top1_edit: bool              # physician changed the top-1
    edit_type: str                  # "unchanged" | "reordered" | "replaced" | "reordered_and_replaced"

    # Legacy convenience (slot-1 only)
    diag_1_label: str
    human_top1_raw: str             # diag_1_correct_differential (may be empty)
    is_top1_error: bool             # diag_1_label == "incorrect"

    reasoning_lines: List[ReasoningLine] = field(default_factory=list)
    diagnosis_order: str = ""
    other_feedback: str = ""


def _parse_reasoning(raw_json: str) -> List[ReasoningLine]:
    if not raw_json or not raw_json.strip():
        return []
    try:
        arr = json.loads(raw_json)
    except (json.JSONDecodeError, TypeError):
        return []
    out: List[ReasoningLine] = []
    for d in arr:
        if not isinstance(d, dict):
            continue
        out.append(
            ReasoningLine(
                original=str(d.get("original", "")),
                edited=str(d.get("edited", "")),
                edits_made=bool(d.get("edits_made", False)),
            )
        )
    return out


def reconstruct_reasoning(lines: List[ReasoningLine], mode: str = "final") -> str:
    """Rebuild the human rationale from per-line edits.

    mode="final"       -> join all non-empty ``edited`` lines (human's final state)
    mode="edited_only" -> join only lines the human actually changed
    """
    picked: List[str] = []
    for ln in lines:
        e = ln.edited.strip()
        if not e or e.lower() == "deleted":
            continue
        if mode == "edited_only" and not ln.edits_made:
            continue
        picked.append(e)
    return " ".join(picked).strip()


def load_records(csv_path=None) -> List[AnnotationRecord]:
    """Load and structure every annotation row.

    Delegates CSV loading + physician-top-1 resolution to
    ``data_norm/text_norm/extract`` so there is exactly one implementation.
    """
    import pandas as pd

    path = csv_path or _EX.ANNOTATIONS_CSV
    raw = pd.read_csv(path)
    raw = raw[raw["marked_complete"].astype(str) == "True"].copy()

    rows_as_dicts = raw.to_dict("records")
    resolved = [_EX.physician_top1(row) for row in rows_as_dicts]
    raw["_phys_top1"] = [text for text, _, _ in resolved]
    raw["_top_slot"] = [slot for _, slot, _ in resolved]
    raw["_edit_type"] = [kind for _, _, kind in resolved]

    records: List[AnnotationRecord] = []
    for _, row in raw.iterrows():
        d1_label = _EX._blank(row.get("diag_1_label"))
        d1_corr = _EX._blank(row.get("diag_1_correct_differential"))
        edit_type = row["_edit_type"]
        top_slot = int(row["_top_slot"])

        # Use reasoning from the promoted slot (not always slot 1)
        reasoning_col = f"reasoning_{top_slot}"
        reasoning_raw = str(row.get(reasoning_col, ""))

        records.append(
            AnnotationRecord(
                login_id=_EX._blank(row.get("login_id")),
                case_id=_EX._blank(row.get("case_id")),
                model=_EX._blank(row.get("model")),
                marked_complete=True,
                model_top1=_EX._blank(row.get("diag_1_name")),
                human_top1=row["_phys_top1"],
                is_top1_edit=(edit_type != "unchanged"),
                edit_type=edit_type,
                diag_1_label=d1_label,
                human_top1_raw=d1_corr,
                is_top1_error=(d1_label == "incorrect"),
                reasoning_lines=_parse_reasoning(reasoning_raw),
                diagnosis_order=_EX._blank(row.get("diagnosis_order")),
                other_feedback=_EX._blank(row.get("other_feedback")),
            )
        )
    return records


def filter_records(
    records: List[AnnotationRecord],
    user: Optional[str] = None,
    model: Optional[str] = None,
    require_complete: bool = True,
    top1_errors_only: bool = True,
    require_correction: bool = True,
) -> List[AnnotationRecord]:
    out = []
    for r in records:
        if user is not None and r.login_id != user:
            continue
        if model is not None and r.model != model:
            continue
        if require_complete and not r.marked_complete:
            continue
        if top1_errors_only and not r.is_top1_error:
            continue
        if require_correction and not r.human_top1_raw:
            continue
        out.append(r)
    return out


def filter_records(
    records: List[AnnotationRecord],
    user: Optional[str] = None,
    model: Optional[str] = None,
    require_complete: bool = True,
    top1_errors_only: bool = True,
    require_correction: bool = True,
) -> List[AnnotationRecord]:
    out = []
    for r in records:
        if user is not None and r.login_id != user:
            continue
        if model is not None and r.model != model:
            continue
        if require_complete and not r.marked_complete:
            continue
        if top1_errors_only and not r.is_top1_error:
            continue
        if require_correction and not r.human_top1_raw:
            continue
        out.append(r)
    return out
