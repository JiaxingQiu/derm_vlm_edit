"""AnnotationRecord: edit-set view of one annotation row."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import List, Optional

import pandas as pd

from ._parsing import _blank, parse_review, rank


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

    model_top1: str
    human_top1: str
    is_top1_edit: bool
    edit_type: str

    diag_1_label: str
    human_top1_raw: str
    is_top1_error: bool

    reasoning_lines: List[ReasoningLine] = field(default_factory=list)
    diagnosis_order: str = ""
    other_feedback: str = ""


def _parse_reasoning(raw_json) -> List[ReasoningLine]:
    raw_json = str(raw_json or "").strip()
    if not raw_json:
        return []
    try:
        arr = json.loads(raw_json)
    except (json.JSONDecodeError, TypeError):
        return []
    out: List[ReasoningLine] = []
    for item in arr:
        if not isinstance(item, dict):
            continue
        out.append(ReasoningLine(
            original=str(item.get("original", "")),
            edited=str(item.get("edited", "")),
            edits_made=bool(item.get("edits_made", False)),
        ))
    return out


def reconstruct_reasoning(lines: List[ReasoningLine], mode: str = "final") -> str:
    picked: List[str] = []
    for line in lines:
        edited = line.edited.strip()
        if not edited or edited.lower() == "deleted":
            continue
        if mode == "edited_only" and not line.edits_made:
            continue
        picked.append(edited)
    return " ".join(picked).strip()


def _physician_top1(row) -> tuple[str, int, str]:
    resolved = rank(parse_review(row), 1)
    return resolved["human_dx"], resolved["human_slot"], resolved["edit_type"]


def load_records(csv_path, users=None, models=None) -> List[AnnotationRecord]:
    raw = pd.read_csv(csv_path)
    raw = raw[raw["marked_complete"].astype(str) == "True"].copy()
    if users is not None:
        raw = raw[raw["login_id"].isin(users)].copy()
    if models is not None:
        raw = raw[raw["model"].isin(models)].copy()

    rows_as_dicts = raw.to_dict("records")
    resolved = [_physician_top1(row) for row in rows_as_dicts]
    raw["_phys_top1"] = [t for t, _, _ in resolved]
    raw["_top_slot"] = [s for _, s, _ in resolved]
    raw["_edit_type"] = [k for _, _, k in resolved]

    records: List[AnnotationRecord] = []
    for _, row in raw.iterrows():
        d1_label = _blank(row.get("diag_1_label"))
        d1_corr = _blank(row.get("diag_1_correct_differential"))
        et = row["_edit_type"]
        top_slot = int(row["_top_slot"])
        records.append(AnnotationRecord(
            login_id=_blank(row.get("login_id")),
            case_id=_blank(row.get("case_id")),
            model=_blank(row.get("model")),
            marked_complete=True,
            model_top1=_blank(row.get("diag_1_name")),
            human_top1=row["_phys_top1"],
            is_top1_edit=(et != "unchanged"),
            edit_type=et,
            diag_1_label=d1_label,
            human_top1_raw=d1_corr,
            is_top1_error=(d1_label == "incorrect"),
            reasoning_lines=_parse_reasoning(row.get(f"reasoning_{top_slot}", "")),
            diagnosis_order=_blank(row.get("diagnosis_order")),
            other_feedback=_blank(row.get("other_feedback")),
        ))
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
    for rec in records:
        if user is not None and rec.login_id != user:
            continue
        if model is not None and rec.model != model:
            continue
        if require_complete and not rec.marked_complete:
            continue
        if top1_errors_only and not rec.is_top1_error:
            continue
        if require_correction and not rec.human_top1_raw:
            continue
        out.append(rec)
    return out
