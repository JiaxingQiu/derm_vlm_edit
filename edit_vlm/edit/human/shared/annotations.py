"""Load and normalize human annotations for one (annotator, model).

Pure data layer: no split logic, no ReasonEdit schema.  Used by intra, inter,
and the visualization interface.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SHARED_ROOT = Path(__file__).resolve().parent     # edit_vlm/edit/human/shared/
_HUMAN_ROOT = _SHARED_ROOT.parent                  # edit_vlm/edit/human/
_EDITING = _HUMAN_ROOT.parent                      # edit_vlm/edit/

for _entry in (_EDITING / "shared",):
    _p = str(_entry)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config as C
from data_engineering.normalize_dx import (
    normalize as normalize_dx,
    Y16_TO_Y_MID,
    Y16_TO_Y3,
)
from data_engineering.parse_annotations import (
    AnnotationRecord,
    filter_records,
    load_records,
    reconstruct_reasoning,
)


# ── Label resolution ─────────────────────────────────────────────────────

def label_at_resolution(y16: str | None, resolution: str) -> str | None:
    """Map a y16 label to the requested grain.  Returns None if unmappable."""
    if y16 is None:
        return None
    if resolution == "y16":
        return y16
    if resolution == "y_mid":
        return Y16_TO_Y_MID.get(y16)
    if resolution == "y3":
        return Y16_TO_Y3.get(y16)
    return y16


# ── Single-record conversion ────────────────────────────────────────────

def record_to_row(
    rec: AnnotationRecord,
    idx: int,
    resolution: str,
    rationale_mode: str = C.RATIONALE_MODE,
) -> dict:
    """Convert one ``AnnotationRecord`` into a flat dict with normalized labels.

    Fields
    ------
    idx : int
        0-based position in the annotation sequence.
    is_edit : bool
        True when the human's resolved top-1 differs from the model's top-1
        at the given label resolution.  Covers both replacements and reorders.
    human_top1_label, model_top1_label : str | None
        Labels at the requested resolution.
    """
    # human_top1 is the resolved final top-1 (replacement or reorder)
    human_text = rec.human_top1
    nd = normalize_dx(human_text) if human_text else None
    md = normalize_dx(rec.model_top1)

    human_y16 = nd.y16 if nd else None
    model_y16 = md.y16

    human_label = label_at_resolution(human_y16, resolution) if human_y16 else None
    model_label = label_at_resolution(model_y16, resolution) if model_y16 else None

    reasoning = reconstruct_reasoning(rec.reasoning_lines, mode=rationale_mode)

    is_edit = (
        rec.is_top1_edit
        and human_label is not None
        and model_label is not None
        and human_label != model_label
    )

    return {
        "idx": idx,
        "login_id": rec.login_id,
        "case_id": rec.case_id,
        "model": rec.model,
        "model_top1": rec.model_top1,
        "model_top1_y16": model_y16,
        "model_top1_label": model_label,
        "human_top1_raw": human_text,
        "human_top1_y16": human_y16,
        "human_top1_label": human_label,
        "is_edit": is_edit,
        "reasoning": reasoning,
        "image": str(C.image_path_for(rec.case_id)),
        "marked_complete": rec.marked_complete,
    }


# ── Bulk loading ─────────────────────────────────────────────────────────

def load_annotations(
    annotator: str,
    model: str,
    resolution: str = "y_mid",
) -> tuple[list[dict], list[dict]]:
    """All annotations for one (annotator, model), split into edits and non-edits.

    Both lists preserve the original annotation order (sample index).

    Parameters
    ----------
    annotator : str
        ``login_id`` in the annotation export.
    model : str
        Annotation ``model`` column value, e.g. ``"MedGemma"`` or ``"DermatoLlama"``.
    resolution : str
        Label grain: ``"y16"``, ``"y_mid"``, or ``"y3"``.

    Returns
    -------
    edits, non_edits : lists of row dicts, each sorted by ``idx``.
    """
    all_records = load_records()
    recs = filter_records(
        all_records,
        user=annotator,
        model=model,
        require_complete=C.REQUIRE_MARKED_COMPLETE,
        top1_errors_only=False,
        require_correction=False,
    )

    edits, non_edits = [], []
    for i, rec in enumerate(recs):
        row = record_to_row(rec, idx=i, resolution=resolution)
        if row["is_edit"]:
            edits.append(row)
        else:
            non_edits.append(row)

    return edits, non_edits
