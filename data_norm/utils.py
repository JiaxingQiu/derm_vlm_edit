"""Score physician top-1 changes against MIDAS pathology.

The physician's top-1 is resolved by extract.py: the slot ranked first in
`diagnosis_order`, after any replacement written in that slot.

Strict:  rule-based y16 equals pathology y16.
Lenient: same, except a free text already judged by GPT-4o as a reasonable
         name for the pathology class also counts. Exact matches stay correct.
         Texts that have not been judged are not promoted.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "editing" / "shared"))

import config as C  # noqa: E402
from data_engineering.normalize_dx import normalize  # noqa: E402
from extract import ANNOTATORS, MODELS, SHORT_NAME, load_annotations  # noqa: E402
from gt import load as load_gt  # noqa: E402

JUDGMENTS = C.DERM_EDIT_ROOT / "data" / "normed" / "llm_judgments.json"


def _pct(c: int, n: int) -> str:
    return f"{c}/{n} ({c / n * 100:.1f}%)" if n else "—"


def _judgments() -> dict:
    if not JUDGMENTS.exists():
        return {}
    return json.loads(JUDGMENTS.read_text())


def _lenient(text: str, rule, gt, judgments: dict):
    if gt is None or rule == gt:
        return rule
    verdict = judgments.get(f"{text}||{gt}")
    if verdict and verdict.get("match"):
        return gt
    return rule


def load_cases() -> pd.DataFrame:
    """Completed reviews for the pipeline annotators and target models.

    A changed review whose top-1 does not map to a y16 class is dropped, so
    model-alone and after-edit accuracy use the same cases.
    """
    gt = load_gt()
    judgments = _judgments()
    df = load_annotations()
    df = df[df["login_id"].isin(ANNOTATORS) & df["model"].isin(MODELS)].copy()
    df["gt_y16"] = df["case_id"].map(gt)
    df["model_y16"] = df["model_top1"].map(lambda text: normalize(text).y16)
    df["physician_y16"] = df["physician_top1"].map(lambda text: normalize(text).y16)
    df["lenient_y16"] = [
        _lenient(text, rule, gold, judgments)
        for text, rule, gold in zip(df["physician_top1"], df["physician_y16"], df["gt_y16"])
    ]

    keep = df["gt_y16"].notna() & df["model_y16"].notna()
    unscorable = df["changed"] & df["physician_y16"].isna()
    cases = df[keep & ~unscorable].copy()

    cases["annotator"] = cases["login_id"].map(SHORT_NAME)
    cases["edited"] = cases["changed"]
    cases["model_ok"] = cases["model_y16"] == cases["gt_y16"]
    cases["after_strict"] = cases["physician_y16"].where(cases["edited"], cases["model_y16"])
    cases["after_lenient"] = cases["lenient_y16"].where(cases["edited"], cases["model_y16"])
    cases["strict_ok"] = cases["after_strict"] == cases["gt_y16"]
    cases["lenient_ok"] = cases["after_lenient"] == cases["gt_y16"]
    return cases


def _metrics(g: pd.DataFrame) -> dict:
    ed = g[g["edited"]]
    out = {"Annotated cases": len(g), "Top-1 edits": len(ed)}
    for rule, col in (("strict", "strict_ok"), ("lenient", "lenient_ok")):
        out[f"Edit accuracy ({rule})"] = _pct(int(ed[col].sum()), len(ed))
    for rule, col in (("strict", "strict_ok"), ("lenient", "lenient_ok")):
        fixed = int((~ed["model_ok"] & ed[col]).sum())
        broke = int((ed["model_ok"] & ~ed[col]).sum())
        out[f"Fixed / broke ({rule})"] = f"{fixed} / {broke} (net {fixed - broke:+d})"
    out["Top-1: model alone"] = _pct(int(g["model_ok"].sum()), len(g))
    for rule, col in (("strict", "strict_ok"), ("lenient", "lenient_ok")):
        out[f"Top-1: after edits ({rule})"] = _pct(int(g[col].sum()), len(g))
    return out


def summary(cases: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """One row per group of `by`, plus 'All'. Metrics are columns."""
    rows = {} if by is None else {k: _metrics(g) for k, g in cases.groupby(by)}
    rows["All"] = _metrics(cases)
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = None
    return table
