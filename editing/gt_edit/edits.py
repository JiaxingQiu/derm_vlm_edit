"""Model errors against MIDAS y16, then one bootstrap draw of them.

The edit target is the case y16. Rationale stays empty: ReasonEdit is in
answer-only mode, and the retrieved fact is the usual top-1 template.
Generation stays on the combined image. The retrieval key is the sibling
requested by ``retrieval_image``.
"""

from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

GT_ROOT = Path(__file__).resolve().parent
EDITING = GT_ROOT.parent
for _entry in (EDITING / "shared", EDITING / "reliability"):
    _path = str(_entry)
    if _path not in sys.path:
        sys.path.insert(0, _path)

import config as C
from data_engineering.extract_dx import extract_top1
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
        "correct": is_correct(top1, y16, y16, "y16"),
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
        "pred_before": top1,
    }


def draw_split(errors: list[dict], correct: list[dict], p: float, seed: int):
    """Sample p% of the errors. Correct cases stay in every draw.

    Returns the codebook rows, the locality rows, and the held-out OOD rows
    (unsampled errors plus every correct case).
    """
    n = len(errors)
    k = int(round(n * (float(p) / 100.0)))
    k = min(max(k, 1), n) if n else 0
    picked = set(random.Random(seed).sample(range(n), k)) if k else set()
    edited = [_project(errors[i], "edit") for i in range(n) if i in picked]
    held = [_project(errors[i], "ood") for i in range(n) if i not in picked]
    locality = [_project(row, "locality") for row in correct]
    ood = held + [_project(row, "ood") for row in correct]
    ood.sort(key=lambda row: row["case_id"])
    return edited, locality, ood
