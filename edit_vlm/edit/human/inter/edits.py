"""Inter-individual: pool annotations from all annotators.

The only inter-specific logic is pooling + conflict resolution.  Annotation
loading comes from ``human/shared/annotations`` and splits from
``human/shared/splits``.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

INTER_ROOT = Path(__file__).resolve().parent       # edit_vlm/edit/human/inter/
HUMAN_ROOT = INTER_ROOT.parent                     # edit_vlm/edit/human/
EDITING = HUMAN_ROOT.parent                        # edit_vlm/edit/

for _entry in (HUMAN_ROOT, HUMAN_ROOT / "shared", EDITING / "shared"):
    _p = str(_entry)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import settings as S
from annotations import load_annotations as _load_single


def load_pooled_annotations(
    annotators: list[str] | None = None,
    model: str = "DermatoLlama",
    resolution: str = S.DEFAULT_LABEL_RESOLUTION,
) -> tuple[list[dict], list[dict], dict]:
    """Pool annotations from multiple annotators with conflict resolution.

    When two annotators reviewed the same (case, model) and assigned different
    corrected labels at the given resolution, the case is dropped.

    Returns
    -------
    edits, non_edits : pooled and de-conflicted lists (re-indexed sequentially)
    report : dict with ``conflicts``, ``per_annotator``, and summary counts
    """
    users = annotators or S.ANNOTATORS
    all_edits: list[dict] = []
    all_non_edits: list[dict] = []
    per_annotator: dict[str, dict] = {}

    for user in users:
        edits, non_edits = _load_single(user, model, resolution)
        per_annotator[user] = {"n_edits": len(edits), "n_non_edits": len(non_edits)}
        all_edits.extend(edits)
        all_non_edits.extend(non_edits)

    edit_by_case: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in all_edits:
        edit_by_case[(row["case_id"], row["model"])].append(row)

    conflicts: list[dict] = []
    clean_edits: list[dict] = []
    for key, rows in edit_by_case.items():
        labels = {row["human_top1_label"] for row in rows}
        if len(labels) > 1:
            conflicts.append({
                "case_id": key[0],
                "model": key[1],
                "users": [row["login_id"] for row in rows],
                "answers": list(labels),
            })
        else:
            clean_edits.append(rows[0])

    combined = sorted(clean_edits + all_non_edits, key=lambda r: r["idx"])
    for i, row in enumerate(combined):
        row["idx"] = i

    final_edits = [r for r in combined if r["is_edit"]]
    final_non_edits = [r for r in combined if not r["is_edit"]]

    report = {
        "conflicts": conflicts,
        "per_annotator": per_annotator,
        "n_pooled_edits": len(final_edits),
        "n_pooled_non_edits": len(final_non_edits),
        "n_dropped_conflicts": len(conflicts),
    }
    return final_edits, final_non_edits, report
