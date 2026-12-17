"""Data loading for the human-edit review viz.

Uses ``data_norm.midas.MIDASDataset`` for ground truth and
``data_norm.reviews.AnnotationExport`` for annotation parsing,
with ``text_norm.taxonomy`` for diagnosis normalization.
"""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent                        # derm_vlm_edit/
DATA_NORM = REPO / "data_norm"
if str(DATA_NORM) not in sys.path:
    sys.path.insert(0, str(DATA_NORM))

from midas import MIDASDataset
from reviews import AnnotationExport, Review, rank
from text_norm.taxonomy import (
    CANON_Y16,
    CANON_Y_MID,
    CANON_Y3,
    Y16_TO_Y_MID,
    normalize as normalize_dx,
)

import settings as S

# ── Singletons (constructed once) ────────────────────────────────────────

DATA_SHARE = REPO / "data" / "data_share"
IMAGE_ROOT = REPO / "data" / "results" / "images"
ANNOTATIONS_CSV = REPO / "data" / "annotations_exports.csv"
USERS_JSON = REPO / "data" / "include_users.json"

_ds = MIDASDataset(DATA_SHARE, IMAGE_ROOT)
_export = AnnotationExport(ANNOTATIONS_CSV, users_json=USERS_JSON)

# ── Category orderings and colors ────────────────────────────────────────

CATEGORY_ORDER = {
    "y_mid": list(CANON_Y_MID),
    "y16": list(CANON_Y16),
    "y3": list(CANON_Y3),
}

_TAB10 = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]
YMID_COLORS = {label: _TAB10[i % len(_TAB10)] for i, label in enumerate(CANON_Y_MID)}
Y16_COLORS = {y16: YMID_COLORS.get(Y16_TO_Y_MID.get(y16, "Other"), "#888") for y16 in CANON_Y16}
Y3_COLORS = {"malignant": "#d62728", "benign": "#2ca02c", "other": "#9467bd"}
COLORS = {"y_mid": YMID_COLORS, "y16": Y16_COLORS, "y3": Y3_COLORS}


# ── Thumbnail cache ──────────────────────────────────────────────────────

_THUMB_CACHE: dict[str, str] = {}
_THUMB_SIZE = (150, 150)
_THUMB_QUALITY = 50


def thumbnail_b64(case_id: str) -> str:
    if case_id in _THUMB_CACHE:
        return _THUMB_CACHE[case_id]
    path = IMAGE_ROOT / f"{case_id}.jpg"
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


# ── Helpers using the OOP classes ────────────────────────────────────────

def _gt_at_resolution(resolution: str) -> dict:
    """Ground-truth label for every case_id at the requested grain."""
    by_case = _ds.by_case()
    return {cid: info[resolution] for cid, info in by_case.items()}


def _filtered_reviews(annotator: str, model: str) -> list[Review]:
    """Filtered and sequenced Review objects via AnnotationExport."""
    df = _export.annotations(users=[annotator], models=[model])
    if df.empty:
        return []
    reviews = _export.reviews(rows=df.to_dict("records"))
    return sorted(reviews, key=lambda r: r.review_seq)


def _resolve_label(text: str | None, resolution: str) -> str | None:
    """Normalize free text and return the label at the requested grain."""
    if not text:
        return None
    nd = normalize_dx(text)
    if nd is None:
        return None
    return getattr(nd, resolution, None)


# ── Annotation loading ───────────────────────────────────────────────────

def load(annotator: str, model: str, resolution: str):
    """Load annotations and return (edits, non_edits, all_rows)."""
    reviews = _filtered_reviews(annotator, model)

    edits, non_edits = [], []
    for review in reviews:
        pair = rank(review, 1)
        model_label = _resolve_label(pair["model_dx"], resolution)
        human_label = _resolve_label(pair["human_dx"], resolution)
        is_edit = (
            pair["edit_type"] != "unchanged"
            and human_label is not None
            and model_label is not None
            and human_label != model_label
        )
        row = {
            "idx": review.review_seq,
            "login_id": review.login_id,
            "case_id": review.case_id,
            "model": review.model,
            "model_top1": pair["model_dx"],
            "model_top1_label": model_label,
            "human_top1_raw": pair["human_dx"],
            "human_top1_label": human_label,
            "is_edit": is_edit,
            "image": str(IMAGE_ROOT / f"{review.case_id}.jpg"),
        }
        if is_edit:
            edits.append(row)
        else:
            non_edits.append(row)

    all_rows = sorted(edits + non_edits, key=lambda r: r["idx"])
    return edits, non_edits, all_rows


def load_all_ranks(annotator: str, model: str, resolution: str) -> list[list[dict]]:
    """Transitions for all 3 ranks. Only label-changing edits included."""
    reviews = _filtered_reviews(annotator, model)
    if not reviews:
        return [[], [], []]

    gt_map = _gt_at_resolution(resolution)
    all_trans = [[], [], []]
    edit_counters = [0, 0, 0]

    for review in reviews:
        for rank_i in range(3):
            pair = rank(review, rank_i + 1)
            model_label = _resolve_label(pair["model_dx"], resolution)
            phys_label = _resolve_label(pair["human_dx"], resolution)
            is_edit = (
                pair["model_dx"] != pair["human_dx"]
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
                    "model_top1": pair["model_dx"],
                    "human_top1_raw": pair["human_dx"],
                    "edit_type": pair["edit_type"],
                    "thumb": thumbnail_b64(review.case_id),
                    "model_reasoning": pair["model_reasoning"],
                    "human_reasoning": pair["human_reasoning"],
                })
                edit_counters[rank_i] += 1

    return all_trans


def review_times(annotator: str, model: str) -> list[dict]:
    reviews = _filtered_reviews(annotator, model)
    return [
        {
            "annotation_index": r.review_seq,
            "duration_seconds": r.duration_seconds,
            "case_id": r.case_id,
        }
        for r in reviews
    ]


def meta():
    return {
        "annotators": S.ANNOTATORS,
        "annotator_names": S.ANNOTATOR_NAMES,
        "models": list(S.MODELS),
        "resolutions": list(S.LABEL_RESOLUTIONS),
        "default_annotator": S.DEFAULT_ANNOTATOR,
        "default_resolution": S.DEFAULT_LABEL_RESOLUTION,
    }
