"""Model errors at the active scoring grain, then one bootstrap draw of them.

Membership and scores follow ``config.NORM_ANSWER`` (default y_mid). The
stored fact stays the case y16: that string is a real diagnosis inside the
correct y_mid bucket, and the scorer already maps it. The coarse class names
(``Melanocytic``, ``Squamous neoplasia``, ``Other``) do not round-trip through
the normalizer, so they are not used as the fact text. Rationale stays empty.
Generation stays on the combined image. The retrieval key is the sibling
requested by ``retrieval_image``.
"""

from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

GT_ROOT = Path(__file__).resolve().parent          # edit_vlm/edit/gt/
EDITING = GT_ROOT.parent                           # edit_vlm/edit/
EVAL = EDITING.parent / "eval"                     # edit_vlm/eval/
for _entry in (EDITING / "shared", EVAL / "reliability"):
    _path = str(_entry)
    if _path not in sys.path:
        sys.path.insert(0, _path)

import config as C
from data_engineering.extract_dx import extract_top1
from data_engineering.normalize_dx import Y16_TO_Y_MID
from retrieval_images import attach, key_path
from run_efficacy import is_correct

PRED_FILES = {
    "medgemma": "medgemma_predictions_reason.csv",
    "dermatollama": "dermato_llama_predictions_reason.csv",
}


def predictions_csv(model_short: str) -> Path:
    return C.DATA_ROOT / PRED_FILES[model_short]


def _row(model_short: str, case_id: str, y16: str, top1: str, image: Path) -> dict:
    annot = C.MODEL_SHORT_TO_ANNOT[model_short]
    y_mid = Y16_TO_Y_MID.get(y16) or ""
    return {
        "image": str(image),
        "question": C.QUESTION,
        "rationale": "",
        "cot": "",
        "login_id": "",
        "model": annot,
        "case_id": case_id,
        "model_top1": top1,
        "y16": y16,
        "y_mid": y_mid,
        "correct": is_correct(top1, y16, y16, C.NORM_ANSWER),
    }


def load_cases(model_short: str, retrieval_image: str = "dscope") -> tuple[list[dict], list[dict]]:
    """Combined-image cases split into errors and already-correct predictions."""
    csv.field_size_limit(min(sys.maxsize, 10 ** 7))
    path = predictions_csv(model_short)
    seen = set()
    errors, correct = [], []
    with open(path, encoding="utf-8-sig", newline="") as handle:
        for rec in csv.DictReader(handle):
            if (rec.get("image_mode") or "").strip() != "combined":
                continue
            case_id = (rec.get("id") or "").strip()
            y16 = (rec.get("y16") or "").strip()
            if not case_id or case_id in seen or not y16:
                continue
            if C.NORM_ANSWER == "y_mid" and not Y16_TO_Y_MID.get(y16):
                continue
            image = C.image_path_for(case_id)
            if not image.exists() or not key_path(case_id, retrieval_image).exists():
                continue
            seen.add(case_id)
            row = _row(
                model_short, case_id, y16,
                extract_top1(rec.get("reason_classify") or ""), image,
            )
            (correct if row["correct"] else errors).append(row)
    errors.sort(key=lambda row: row["case_id"])
    correct.sort(key=lambda row: row["case_id"])
    attach(errors, retrieval_image)
    attach(correct, retrieval_image)
    return errors, correct


def _project(row: dict, kind: str) -> dict:
    y16 = row["y16"]
    y_mid = row.get("y_mid") or Y16_TO_Y_MID.get(y16) or ""
    top1 = row["model_top1"]
    prefix = {"edit": "gt", "locality": "locality", "ood": "ood"}[kind]
    answer = top1 if kind == "locality" else y16
    return {
        "uid": f"{prefix}__{row['model']}__{row['case_id']}",
        "image": row["image"],
        "key_image": row.get("key_image", ""),
        "question": row["question"],
        "answer": answer,
        "rationale": "",
        "cot": "",
        "login_id": "",
        "model": row["model"],
        "case_id": row["case_id"],
        "model_top1": top1,
        "human_top1_raw": y16,
        "human_top1_y16": y16,
        "human_top1_y_mid": y_mid,
        "pred_before": top1,
    }


def _edit_count(n: int, p: float) -> int:
    k = int(round(n * (float(p) / 100.0)))
    return min(max(k, 1), n) if n else 0


def _quotas(groups: dict[str, list[int]], k: int) -> dict[str, int]:
    """Largest-remainder allocation of ``k`` seats across ymid groups."""
    n = sum(len(idx) for idx in groups.values())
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


def _pick(errors: list[dict], p: float, seed: int, split: str) -> set[int]:
    n = len(errors)
    k = _edit_count(n, p)
    if not k:
        return set()
    if split == "random":
        return set(random.Random(seed).sample(range(n), k))
    if split != "ymid":
        raise ValueError(f"split must be ymid or random, got {split!r}")
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(errors):
        groups.setdefault(row.get("y_mid") or "", []).append(i)
    rng = random.Random(seed)
    quota = _quotas(groups, k)
    picked: list[int] = []
    for label in sorted(groups):
        picked.extend(rng.sample(groups[label], quota[label]))
    return set(picked)


def draw_split(errors: list[dict], correct: list[dict], p: float, seed: int, split: str = "ymid"):
    """Sample p% of the errors. Correct cases stay in every draw.

    ``ymid`` takes that share inside each ymid class, so the codebook and the
    held-out errors keep the class mix. ``random`` is the unstratified draw.
    Returns the codebook rows, the locality rows, and the held-out OOD rows
    (unsampled errors plus every correct case).
    """
    n = len(errors)
    picked = _pick(errors, p, seed, split)
    edited = [_project(errors[i], "edit") for i in range(n) if i in picked]
    held = [_project(errors[i], "ood") for i in range(n) if i not in picked]
    locality = [_project(row, "locality") for row in correct]
    ood = held + [_project(row, "ood") for row in correct]
    ood.sort(key=lambda row: row["case_id"])
    if split == "ymid" and errors:
        parts = []
        for label in sorted({row.get("y_mid") or "" for row in errors}):
            pool = sum(1 for row in errors if (row.get("y_mid") or "") == label)
            kept = sum(1 for row in edited if row.get("human_top1_y_mid") == label)
            parts.append(f"{label} {kept}/{pool}")
        print(f"[split] ymid p={p:g} " + ", ".join(parts), flush=True)
    return edited, locality, ood
