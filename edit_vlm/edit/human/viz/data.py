"""Data loading and transition computation for the human-edit viz.

Wraps ``human/shared/annotations`` and ``data_norm/reviews``
to compute per-rank transition records for the arrow plots.
"""

from __future__ import annotations

import base64
import io
import sys
from collections import Counter
from pathlib import Path

_VIZ = Path(__file__).resolve().parent             # edit_vlm/edit/human/viz/
_HUMAN = _VIZ.parent                               # edit_vlm/edit/human/
_EDITING = _HUMAN.parent                           # edit_vlm/edit/
_DERM_ROOT = _EDITING.parent.parent                # derm_vlm_edit/

for _p in (_HUMAN / "shared", _HUMAN, _EDITING / "shared", _DERM_ROOT):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from annotations import load_annotations, label_at_resolution
from data_norm.text_norm.taxonomy import (
    CANON_Y_MID, CANON_Y16, CANON_Y3, Y16_TO_Y_MID,
    normalize as normalize_dx,
)
from data_norm.reviews import AnnotationExport, load_reviews, rank
from data_norm.midas import MIDASDataset
import config as _C
import settings as S

# Fixed category orderings (top → bottom on the Y-axis)
CATEGORY_ORDER = {
    "y_mid": list(CANON_Y_MID),          # derived from CANON_Y_MID in normalize_dx
    "y16": list(CANON_Y16),
    "y3": list(CANON_Y3),
}

# Colors per ymid category — auto-resolved from CANON_Y_MID so adding or
# renaming classes in normalize_dx.py requires no change here.
_TAB10 = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]
YMID_COLORS = {label: _TAB10[i % len(_TAB10)]
               for i, label in enumerate(CANON_Y_MID)}

# Extend to y16 by inheriting from ymid parent
Y16_COLORS = {y16: YMID_COLORS.get(Y16_TO_Y_MID.get(y16, "Other"), "#888")
              for y16 in CANON_Y16}

Y3_COLORS = {
    "malignant": "#d62728",
    "benign": "#2ca02c",
    "other": "#9467bd",
}

COLORS = {
    "y_mid": YMID_COLORS,
    "y16": Y16_COLORS,
    "y3": Y3_COLORS,
}


# ── Thumbnail cache ──────────────────────────────────────────────────────

_THUMB_CACHE: dict[str, str] = {}
_THUMB_SIZE = (150, 150)
_THUMB_QUALITY = 50


def thumbnail_b64(case_id: str) -> str:
    """Return a small base64-encoded JPEG thumbnail for a case image."""
    if case_id in _THUMB_CACHE:
        return _THUMB_CACHE[case_id]
    path = _C.image_path_for(case_id)
    if not path.is_file():
        _THUMB_CACHE[case_id] = ""
        return ""
    try:
        from PIL import Image
        img = Image.open(path)
        img.thumbnail(_THUMB_SIZE)
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=_THUMB_QUALITY)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        _THUMB_CACHE[case_id] = b64
        return b64
    except Exception:
        _THUMB_CACHE[case_id] = ""
        return ""


def load(annotator: str, model: str, resolution: str):
    """Load annotations and return (edits, non_edits, all_rows).

    ``all_rows`` is edits + non_edits merged back and sorted by ``idx``.
    """
    edits, non_edits = load_annotations(annotator, model, resolution)
    all_rows = sorted(edits + non_edits, key=lambda r: r["idx"])
    return edits, non_edits, all_rows


def transitions(edits: list[dict]) -> list[dict]:
    """Build transition records for the arrow plot.

    Each record has: edit_index, annotation_index (idx), case_id,
    model_label, human_label, model_top1, human_top1_raw.
    """
    out = []
    for i, row in enumerate(edits):
        out.append({
            "edit_index": i,
            "annotation_index": row["idx"],
            "case_id": row["case_id"],
            "model_label": row["model_top1_label"],
            "human_label": row["human_top1_label"],
            "model_top1": row["model_top1"],
            "human_top1_raw": row["human_top1_raw"],
        })
    return out


def heatmap_matrix(edits: list[dict], categories: list[str]):
    """model_label × human_label count matrix.

    Returns (matrix, row_labels, col_labels) where matrix[i][j] is the count
    of edits where model predicted row i and human corrected to col j.
    """
    counts = Counter((row["model_top1_label"], row["human_top1_label"]) for row in edits)
    present_src = {row["model_top1_label"] for row in edits}
    present_tgt = {row["human_top1_label"] for row in edits}
    cats = [c for c in categories if c in present_src or c in present_tgt]
    matrix = []
    for src in cats:
        row = [counts.get((src, tgt), 0) for tgt in cats]
        matrix.append(row)
    return matrix, cats, cats


def cumulative_composition(edits: list[dict], categories: list[str]):
    """Cumulative count of each corrected label over edit index.

    Returns {label: [count_at_0, count_at_1, ...]} for stacked area.
    """
    running = {c: [] for c in categories}
    totals = {c: 0 for c in categories}
    for row in edits:
        label = row.get("human_top1_label") or "<unknown>"
        if label in totals:
            totals[label] += 1
        for c in categories:
            running[c].append(totals[c])
    return running


def edit_rate(all_rows: list[dict], window: int = 10):
    """Rolling edit rate over annotation index.

    Returns (indices, rates) where rates[i] is the fraction of edits
    in the window ending at index i.
    """
    is_edit = [1 if r["is_edit"] else 0 for r in all_rows]
    indices, rates = [], []
    for i in range(len(is_edit)):
        start = max(0, i - window + 1)
        chunk = is_edit[start:i + 1]
        indices.append(all_rows[i]["idx"])
        rates.append(sum(chunk) / len(chunk))
    return indices, rates


def _gt_at_resolution(resolution: str) -> dict[str, str | None]:
    """Ground-truth biopsy label for every case_id at the requested grain."""
    ds = MIDASDataset(_C.DATA_SHARE, _C.IMAGE_ROOT)
    if resolution == "y16":
        return ds.gt()
    if resolution == "y3":
        return ds.gt_y3()
    return ds.gt_y_mid()


def load_all_ranks(annotator: str, model: str, resolution: str) -> list[list[dict]]:
    """Load transitions for all 3 differential ranks.

    Returns [rank1_transitions, rank2_transitions, rank3_transitions].
    Each is a list of transition dicts (same schema as ``transitions()``).
    Only rows where the label *changed* at the given resolution are included.
    ``annotation_index`` is the review's position in ``updated_at`` order.
    """
    export = AnnotationExport(_C.ANNOTATIONS_CSV, users=[annotator], models=[model])
    df = export.annotations()
    if df.empty:
        return [[], [], []]

    gt_map = _gt_at_resolution(resolution)

    reviews = sorted(
        load_reviews(df.to_dict("records")),
        key=lambda review: review.review_seq,
    )
    all_trans = [[], [], []]
    edit_counters = [0, 0, 0]

    for review in reviews:
        for rank_i in range(3):
            pair = rank(review, rank_i + 1)
            model_text = pair["model_dx"]
            phys_text = pair["human_dx"]

            md = normalize_dx(model_text) if model_text else None
            pd_ = normalize_dx(phys_text) if phys_text else None

            model_y16 = md.y16 if md else None
            phys_y16 = pd_.y16 if pd_ else None
            model_label = label_at_resolution(model_y16, resolution)
            phys_label = label_at_resolution(phys_y16, resolution)

            is_edit = (
                model_text != phys_text
                and model_label is not None
                and phys_label is not None
                and model_label != phys_label
            )

            if is_edit:
                all_trans[rank_i].append({
                    "edit_index": edit_counters[rank_i],
                    "annotation_index": review.review_seq,
                    "case_id": review.case_id,
                    "model_label": model_label,
                    "human_label": phys_label,
                    "gt_label": gt_map.get(review.case_id),
                    "model_top1": model_text,
                    "human_top1_raw": phys_text,
                    "thumb": thumbnail_b64(review.case_id),
                    "model_reasoning": pair["model_reasoning"],
                    "human_reasoning": pair["human_reasoning"],
                })
                edit_counters[rank_i] += 1

    return all_trans


def review_times(annotator: str, model: str) -> list[dict]:
    """One point per review: review index and total time elapsed.

    ``duration_seconds`` is the annotation export's ``total_duration_seconds``.
    Ordered by ``review_seq``, the same x used by the arrow plots.
    """
    export = AnnotationExport(_C.ANNOTATIONS_CSV, users=[annotator], models=[model])
    df = export.annotations()
    if df.empty:
        return []
    reviews = sorted(
        load_reviews(df.to_dict("records")),
        key=lambda review: review.review_seq,
    )
    return [
        {
            "annotation_index": review.review_seq,
            "duration_seconds": review.duration_seconds,
            "case_id": review.case_id,
        }
        for review in reviews
    ]


def meta():
    """Available selectors for the UI."""
    return {
        "annotators": S.ANNOTATORS,
        "annotator_names": S.ANNOTATOR_NAMES,
        "models": list(S.MODELS),
        "resolutions": list(S.LABEL_RESOLUTIONS),
        "default_annotator": S.DEFAULT_ANNOTATOR,
        "default_resolution": S.DEFAULT_LABEL_RESOLUTION,
    }
