"""Split strategies and ReasonEdit-schema projection for human-feedback edits.

Pure logic: no I/O, no VLM loading.  Used by both intra and inter modules.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

_SHARED_ROOT = Path(__file__).resolve().parent     # edit_vlm/edit/human/shared/
_EDITING = _SHARED_ROOT.parent.parent              # edit_vlm/edit/

_p = str(_EDITING / "shared")
if _p not in sys.path:
    sys.path.insert(0, _p)

import config as C


# ── Projection (row → ReasonEdit schema) ────────────────────────────────

def project(row: dict, kind: str) -> dict:
    """Project a loaded annotation row into the ReasonEdit codebook / eval schema.

    Parameters
    ----------
    kind : ``"edit"`` | ``"locality"`` | ``"ood"``
    """
    top1 = row["model_top1"]
    prefix = {"edit": "human", "locality": "locality", "ood": "ood"}[kind]
    safe_user = row["login_id"].replace("@", "_at_").replace(".", "_")

    answer = top1 if kind == "locality" else row["human_top1_raw"]

    return {
        "uid": f"{prefix}__{safe_user}__{row['model']}__{row['case_id']}",
        "image": row["image"],
        "key_image": "",
        "question": C.QUESTION,
        "answer": answer,
        "rationale": row.get("reasoning", ""),
        "cot": row.get("reasoning", ""),
        "login_id": row["login_id"],
        "model": row["model"],
        "case_id": row["case_id"],
        "model_top1": top1,
        "human_top1_raw": row["human_top1_raw"],
        "human_top1_y16": row["human_top1_y16"],
        "human_top1_label": row.get("human_top1_label") or "",
        "model_top1_label": row.get("model_top1_label") or "",
        "pred_before": top1,
        "idx": row["idx"],
    }


# ── Counts / quotas ─────────────────────────────────────────────────────

def edit_count(n: int, p: float) -> int:
    """How many items to pick from *n* at percentage *p* (1–100)."""
    k = int(round(n * (float(p) / 100.0)))
    return min(max(k, 1), n) if n else 0


def proportional_quotas(groups: dict[str, list[int]], k: int) -> dict[str, int]:
    """Largest-remainder proportional allocation of *k* seats across groups."""
    n = sum(len(idx) for idx in groups.values())
    if n == 0:
        return {label: 0 for label in groups}
    raw = {label: len(idx) * k / n for label, idx in groups.items()}
    quota = {label: min(len(groups[label]), int(raw[label])) for label in groups}
    left = k - sum(quota.values())
    order = sorted(
        groups,
        key=lambda label: (raw[label] - quota[label], len(groups[label]), label),
        reverse=True,
    )
    for label in order:
        if left <= 0:
            break
        if quota[label] >= len(groups[label]):
            continue
        quota[label] += 1
        left -= 1
    return quota


# ── Split: longitudinal ─────────────────────────────────────────────────

def split_longitudinal(
    edits: list[dict],
    non_edits: list[dict],
    p: float,
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """First-p% temporal split.

    Parameters
    ----------
    edits, non_edits : lists sorted by annotation order (``idx``).
    p : float
        Percentage (1–100) of each stream to use for the edit / locality sets.

    Returns
    -------
    edit_set : first p% of edits → codebook for ReasonEdit
    locality : first p% of non-edits → in-distribution locality evaluation
    ood_generality : remaining edits → OOD generality evaluation
    ood_locality : remaining non-edits → OOD locality evaluation
    """
    n_edit = edit_count(len(edits), p)
    n_loc = edit_count(len(non_edits), p)

    edit_set = [project(row, "edit") for row in edits[:n_edit]]
    ood_generality = [project(row, "ood") for row in edits[n_edit:]]
    locality = [project(row, "locality") for row in non_edits[:n_loc]]
    ood_locality = [project(row, "locality") for row in non_edits[n_loc:]]

    _log_split("longitudinal", p, edits, edit_set, ood_generality)
    return edit_set, locality, ood_generality, ood_locality


# ── Split: stratified-temporal by corrected label ────────────────────────

def split_stratified(
    edits: list[dict],
    non_edits: list[dict],
    p: float,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Stratified-temporal split: first p% per corrected-label stratum.

    Within each label group the edits are already sorted by annotation order,
    so taking the first ``quota`` items preserves temporal ordering while
    ensuring every label class is represented proportionally.

    Parameters
    ----------
    edits, non_edits : annotation lists sorted by annotation order.
    p : float
        Percentage (1–100) of edits per corrected-label stratum to use.
    seed : int
        Unused (kept for API compat); no randomness needed.

    Returns
    -------
    edit_set : first p% of edits per stratum → codebook
    locality : non-edits whose ``idx`` ≤ last edit_set idx → in-distribution locality
    ood_generality : remaining edits → OOD generality evaluation
    ood_locality : remaining non-edits → OOD locality evaluation
    """
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(edits):
        label = row.get("human_top1_label") or "<unknown>"
        groups.setdefault(label, []).append(i)

    k = edit_count(len(edits), p)
    quota = proportional_quotas(groups, k)

    picked: set[int] = set()
    for label in sorted(groups):
        # Take the first quota[label] items (temporal order within stratum)
        picked.update(groups[label][: quota[label]])

    edit_set = [project(edits[i], "edit") for i in range(len(edits)) if i in picked]
    ood_generality = [project(edits[i], "ood") for i in range(len(edits)) if i not in picked]

    # Split non-edits at the temporal boundary of the edit set
    if picked:
        max_edit_idx = max(edits[i]["idx"] for i in picked)
        locality = [project(r, "locality") for r in non_edits if r["idx"] <= max_edit_idx]
        ood_locality = [project(r, "locality") for r in non_edits if r["idx"] > max_edit_idx]
    else:
        locality = [project(r, "locality") for r in non_edits]
        ood_locality = []

    _log_split("stratified", p, edits, edit_set, ood_generality)
    return edit_set, locality, ood_generality, ood_locality


# ── Logging ──────────────────────────────────────────────────────────────

def _log_split(strategy, p, edits, edit_set, ood):
    parts = []
    labels = sorted({row.get("human_top1_label") or "<unknown>" for row in edits})
    for label in labels:
        pool = sum(1 for row in edits if (row.get("human_top1_label") or "<unknown>") == label)
        kept = sum(1 for row in edit_set if row.get("human_top1_label") == label)
        parts.append(f"{label} {kept}/{pool}")
    print(f"[split] {strategy} p={p:g} " + ", ".join(parts), flush=True)
