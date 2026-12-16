"""One parsed review per annotation-export row.

A review is one physician, one lesion, and one model's three-item
differential. The physician may replace a slot's diagnosis, edit its
reasoning, and rerank the slots. Rank k compares the model's slot k with
the slot the physician placed at position k.

This module parses text and reasoning only. Diagnosis granularity is applied
by the caller.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, replace

import pandas as pd


def _blank(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def _order(value) -> list[int]:
    try:
        order = json.loads(value) if isinstance(value, str) and value.strip() else [1, 2, 3]
    except json.JSONDecodeError:
        return [1, 2, 3]
    if (isinstance(order, list) and len(order) >= 3
            and all(slot in (1, 2, 3) for slot in order[:3])):
        return [int(slot) for slot in order[:3]]
    return [1, 2, 3]


def _cell(row, column: str):
    if isinstance(row, dict):
        return row.get(column, "")
    return row[column]


def _lines(raw) -> list[dict]:
    text = _blank(raw)
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return []
    return [line for line in parsed if isinstance(line, dict)]


def _sentence(text: str) -> str:
    text = text.strip()
    if text and not text.endswith("."):
        text += "."
    return text


def _join(parts: list[str]) -> str:
    return " ".join(sentence for sentence in (_sentence(part) for part in parts) if sentence)


def _typed(line: dict) -> bool:
    """A line the physician added. Its ``original`` is the placeholder ``deleted``."""
    return _blank(line.get("original")).lower() == "deleted"


def _touched(line: dict) -> bool:
    """A model line the physician rewrote or deleted."""
    if bool(line.get("edits_made")):
        return True
    return _blank(line.get("edited")) != _blank(line.get("original"))


@dataclass(frozen=True)
class Slot:
    slot: int
    model_dx: str
    human_dx: str
    replaced: bool
    model_reasoning: str
    human_reasoning: str


@dataclass(frozen=True)
class Review:
    login_id: str
    case_id: str
    model: str
    updated_at: pd.Timestamp
    duration_seconds: float
    order: tuple[int, int, int]
    slots: tuple[Slot, Slot, Slot]
    review_seq: int = -1


def _reasoning(raw, replaced: bool) -> tuple[str, str]:
    """Model reasoning, and the human reasoning that follows the review rules."""
    model_parts: list[str] = []
    typed_parts: list[str] = []
    surviving: list[str] = []
    touched = False
    for line in _lines(raw):
        if _typed(line):
            typed_parts.append(_blank(line.get("edited")))
            continue
        model_parts.append(_blank(line.get("original")))
        edited = _blank(line.get("edited"))
        if _touched(line):
            touched = True
        if edited:
            surviving.append(edited)
    if replaced and touched:
        human_parts = typed_parts + surviving
    elif replaced:
        human_parts = typed_parts
    else:
        human_parts = surviving
    return _join(model_parts), _join(human_parts)


def _slot(row, slot: int) -> Slot:
    name = _blank(_cell(row, f"diag_{slot}_name"))
    correction = _blank(_cell(row, f"diag_{slot}_correct_differential"))
    flagged = _blank(_cell(row, f"diag_{slot}_label")) == "incorrect"
    replaced = flagged and bool(correction)
    model_reasoning, human_reasoning = _reasoning(
        _cell(row, f"reasoning_{slot}"), replaced
    )
    return Slot(
        slot=slot,
        model_dx=name,
        human_dx=correction if replaced else name,
        replaced=replaced,
        model_reasoning=model_reasoning,
        human_reasoning=human_reasoning,
    )


def _timestamp(value) -> pd.Timestamp:
    text = _blank(value)
    if not text:
        return pd.NaT
    return pd.to_datetime(text, utc=True, errors="coerce")


def _duration(value) -> float:
    text = _blank(value)
    if not text:
        return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def parse_review(row) -> Review:
    """Parse one annotation row. ``review_seq`` is filled by ``load_reviews``."""
    order = tuple(_order(_cell(row, "diagnosis_order")))
    return Review(
        login_id=_blank(_cell(row, "login_id")),
        case_id=_blank(_cell(row, "case_id")),
        model=_blank(_cell(row, "model")),
        updated_at=_timestamp(_cell(row, "updated_at")),
        duration_seconds=_duration(_cell(row, "total_duration_seconds")),
        order=order,  # type: ignore[arg-type]
        slots=tuple(_slot(row, slot) for slot in (1, 2, 3)),
    )


def load_reviews(rows) -> list[Review]:
    """Parse rows and number each (annotator, model) by ``updated_at``.

    Ties keep the incoming row order.
    """
    parsed = [parse_review(row) for row in rows]
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, review in enumerate(parsed):
        groups[(review.login_id, review.model)].append(index)
    seq = [-1] * len(parsed)
    for indexes in groups.values():
        indexes.sort(key=lambda index: (parsed[index].updated_at, index))
        for number, index in enumerate(indexes):
            seq[index] = number
    return [replace(review, review_seq=seq[index]) for index, review in enumerate(parsed)]


def rank(review: Review, k: int) -> dict:
    """Model rank ``k`` against the physician's rank ``k``. ``k`` is 1, 2, or 3."""
    if k not in (1, 2, 3):
        raise ValueError(f"rank must be 1, 2, or 3, got {k}")
    model_slot = k
    human_slot = review.order[k - 1]
    model = review.slots[model_slot - 1]
    human = review.slots[human_slot - 1]
    moved = human_slot != model_slot
    if moved and human.replaced:
        edit_type = "reordered_and_replaced"
    elif moved:
        edit_type = "reordered"
    elif human.replaced:
        edit_type = "replaced"
    else:
        edit_type = "unchanged"
    return {
        "model_slot": model_slot,
        "human_slot": human_slot,
        "model_dx": model.model_dx,
        "human_dx": human.human_dx,
        "model_reasoning": model.model_reasoning,
        "human_reasoning": human.human_reasoning,
        "edit_type": edit_type,
    }
