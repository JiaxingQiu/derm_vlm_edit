"""Score physician top-1 changes against MIDAS pathology.

The physician's top-1 is resolved by extract.py: the slot ranked first in
`diagnosis_order`, after any replacement written in that slot.

Strict:  rule-based y16 equals pathology y16.
Lenient: same, except a free text already judged by GPT-5.4 as a reasonable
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
sys.path.insert(0, str(HERE.parents[1] / "edit_vlm" / "edit" / "shared"))

import config as C  # noqa: E402
from data_engineering.normalize_dx import normalize, to_y3, to_y_mid  # noqa: E402
from extract import (  # noqa: E402
    ANNOTATORS, MODELS, SHORT_NAME, load_annotations, slot_text, _blank,
)
from gt import load as load_gt, load_y3, load_y_mid  # noqa: E402

JUDGMENTS = C.DERM_EDIT_ROOT / "data" / "normed" / "llm_judgments.json"


def _pct(c: int, n: int) -> str:
    return f"{c / n * 100:.1f}%" if n else "—"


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

    # top-1
    cases["model_ok"] = cases["model_y16"] == cases["gt_y16"]
    cases["after_strict"] = cases["physician_y16"].where(cases["edited"], cases["model_y16"])
    cases["after_lenient"] = cases["lenient_y16"].where(cases["edited"], cases["model_y16"])
    cases["strict_ok"] = cases["after_strict"] == cases["gt_y16"]
    cases["lenient_ok"] = cases["after_lenient"] == cases["gt_y16"]

    # top-3: any of the 3 slots correct.
    # Strict: rule map only. Lenient: also accepts a saved GPT judgment on
    # that slot's text (all 3 slots are judged in soft_normalize).
    rows = cases.to_dict("records")
    model_top3, phys_top3, phys_top3_lenient = [], [], []
    for r in rows:
        gt_y = r["gt_y16"]
        m3 = any(normalize(_blank(r[f"diag_{i}_name"])).y16 == gt_y for i in (1, 2, 3))
        texts = [slot_text(r, i) for i in (1, 2, 3)]
        rules = [normalize(t).y16 for t in texts]
        p3 = any(rule == gt_y for rule in rules)
        p3_len = any(
            _lenient(text, rule, gt_y, judgments) == gt_y
            for text, rule in zip(texts, rules)
        )
        model_top3.append(m3)
        phys_top3.append(p3 if r["edited"] else m3)
        phys_top3_lenient.append(p3_len if r["edited"] else m3)
    cases["model_top3_ok"] = model_top3
    cases["after_top3_ok"] = phys_top3
    cases["after_top3_lenient_ok"] = phys_top3_lenient
    return cases


def load_cases_y3() -> pd.DataFrame:
    """Same reviews as load_cases, scored on MIDAS y3 (malignant / benign / other).

    Free text still goes through the y16 rules, then Y16_TO_Y3. A review is
    dropped when y3 conflicts, the model top-1 has no y3, or a changed top-1
    has no y3. Lenient keeps a strict y3 match and also a saved GPT-5.4 y16
    judgment that the free text names the pathology class. Top-3 is the y3 of
    any slot, with no extra judgment.
    """
    gt16 = load_gt()
    gt3 = load_y3()
    judgments = _judgments()
    df = load_annotations()
    df = df[df["login_id"].isin(ANNOTATORS) & df["model"].isin(MODELS)].copy()
    df["gt_y16"] = df["case_id"].map(gt16)
    df["gt_y3"] = df["case_id"].map(gt3)
    df["model_y3"] = df["model_top1"].map(to_y3)
    df["physician_y3"] = df["physician_top1"].map(to_y3)

    keep = df["gt_y3"].notna() & df["model_y3"].notna()
    unscorable = df["changed"] & df["physician_y3"].isna()
    cases = df[keep & ~unscorable].copy()

    cases["annotator"] = cases["login_id"].map(SHORT_NAME)
    cases["edited"] = cases["changed"]
    cases["model_ok"] = cases["model_y3"] == cases["gt_y3"]
    cases["after_strict"] = cases["physician_y3"].where(cases["edited"], cases["model_y3"])
    cases["strict_ok"] = cases["after_strict"] == cases["gt_y3"]
    promoted = pd.Series(
        [
            bool(edited and gold and (judgments.get(f"{text}||{gold}") or {}).get("match"))
            for text, gold, edited in zip(cases["physician_top1"], cases["gt_y16"], cases["edited"])
        ],
        index=cases.index,
    )
    cases["lenient_ok"] = cases["strict_ok"] | promoted

    rows = cases.to_dict("records")
    model_top3, phys_top3, phys_top3_lenient = [], [], []
    for r in rows:
        gold = r["gt_y3"]
        gt16 = r["gt_y16"]
        m3 = any(to_y3(_blank(r[f"diag_{i}_name"])) == gold for i in (1, 2, 3))
        texts = [slot_text(r, i) for i in (1, 2, 3)]
        p3 = any(to_y3(t) == gold for t in texts)
        if gt16:
            lenient_y16s = [_lenient(t, normalize(t).y16, gt16, judgments) for t in texts]
            p3_len = any(to_y3(v) == gold for v in lenient_y16s if v is not None)
        else:
            p3_len = p3
        model_top3.append(m3)
        phys_top3.append(p3 if r["edited"] else m3)
        phys_top3_lenient.append(p3_len if r["edited"] else m3)
    cases["model_top3_ok"] = model_top3
    cases["after_top3_ok"] = phys_top3
    cases["after_top3_lenient_ok"] = phys_top3_lenient
    return cases


def load_cases_y_mid() -> pd.DataFrame:
    """Same reviews as load_cases, scored on the 5-class y_mid grouping.

    Free text still goes through the y16 rules, then Y16_TO_Y_MID. A review is
    dropped when the lesion's images disagree on y_mid, the model top-1 has no
    y_mid, or a changed top-1 has no y_mid. y16 labels that share a y_mid class
    still score. Lenient keeps a strict y_mid match and also a saved GPT-5.4 y16
    judgment that the free text names the pathology class (that class shares
    y_mid with the gold label). Top-3 is the y_mid of any slot, with no extra judgment.
    """
    gt16 = load_gt()
    gt_mid = load_y_mid()
    judgments = _judgments()
    df = load_annotations()
    df = df[df["login_id"].isin(ANNOTATORS) & df["model"].isin(MODELS)].copy()
    df["gt_y16"] = df["case_id"].map(gt16)
    df["gt_y_mid"] = df["case_id"].map(gt_mid)
    df["model_y_mid"] = df["model_top1"].map(to_y_mid)
    df["physician_y_mid"] = df["physician_top1"].map(to_y_mid)

    keep = df["gt_y_mid"].notna() & df["model_y_mid"].notna()
    unscorable = df["changed"] & df["physician_y_mid"].isna()
    cases = df[keep & ~unscorable].copy()

    cases["annotator"] = cases["login_id"].map(SHORT_NAME)
    cases["edited"] = cases["changed"]
    cases["model_ok"] = cases["model_y_mid"] == cases["gt_y_mid"]
    cases["after_strict"] = cases["physician_y_mid"].where(cases["edited"], cases["model_y_mid"])
    cases["strict_ok"] = cases["after_strict"] == cases["gt_y_mid"]
    promoted = pd.Series(
        [
            bool(edited and gold and (judgments.get(f"{text}||{gold}") or {}).get("match"))
            for text, gold, edited in zip(cases["physician_top1"], cases["gt_y16"], cases["edited"])
        ],
        index=cases.index,
    )
    cases["lenient_ok"] = cases["strict_ok"] | promoted

    rows = cases.to_dict("records")
    model_top3, phys_top3, phys_top3_lenient = [], [], []
    for r in rows:
        gold = r["gt_y_mid"]
        gt16 = r["gt_y16"]
        m3 = any(to_y_mid(_blank(r[f"diag_{i}_name"])) == gold for i in (1, 2, 3))
        texts = [slot_text(r, i) for i in (1, 2, 3)]
        p3 = any(to_y_mid(t) == gold for t in texts)
        if gt16:
            lenient_y16s = [_lenient(t, normalize(t).y16, gt16, judgments) for t in texts]
            p3_len = any(to_y_mid(v) == gold for v in lenient_y16s if v is not None)
        else:
            p3_len = p3
        model_top3.append(m3)
        phys_top3.append(p3 if r["edited"] else m3)
        phys_top3_lenient.append(p3_len if r["edited"] else m3)
    cases["model_top3_ok"] = model_top3
    cases["after_top3_ok"] = phys_top3
    cases["after_top3_lenient_ok"] = phys_top3_lenient
    return cases


# ── table builders ───────────────────────────────────────────────────────

def _overview(g: pd.DataFrame, ok_col: str, top3_col: str) -> dict:
    ed = g[g["edited"]]
    n, ne = len(g), len(ed)
    fixed = int((~ed["model_ok"] & ed[ok_col]).sum())
    broke = int((ed["model_ok"] & ~ed[ok_col]).sum())
    return {
        "#1 Edits": ne,
        "Model acc on #1 edits": _pct(int(ed["model_ok"].sum()), ne),
        "Human acc on #1 edits": _pct(int(ed[ok_col].sum()), ne),
        "Fixed / Broke": f"{fixed} / {broke}",
        "All": n,
        "Model top-1 acc on all": _pct(int(g["model_ok"].sum()), n),
        "After edit top-1 acc on all": _pct(int(g[ok_col].sum()), n),
        "Model top-3 acc on all": _pct(int(g["model_top3_ok"].sum()), n),
        "After edit top-3 acc on all": _pct(int(g[top3_col].sum()), n),
    }


def _edit_row(ed: pd.DataFrame, ok_col: str) -> dict:
    n = len(ed)
    return {
        "N": n,
        "Model acc on #1 edits": _pct(int(ed["model_ok"].sum()), n),
        "Human acc on #1 edits": _pct(int(ed[ok_col].sum()), n),
    }


def summary(cases: pd.DataFrame, by: str, mode: str = "strict") -> pd.DataFrame:
    """One row per group of `by`, with 'All' first."""
    ok = "strict_ok" if mode == "strict" else "lenient_ok"
    top3 = "after_top3_ok" if mode == "strict" else "after_top3_lenient_ok"
    rows = {"All": _overview(cases, ok, top3)}
    rows.update({k: _overview(g, ok, top3) for k, g in cases.groupby(by)})
    return pd.DataFrame.from_dict(rows, orient="index")


_TYPE_LABELS = {
    "reordered": "Reordered top-1",
    "replaced": "Replaced top-1",
    "reordered_and_replaced": "Reordered + replaced",
}


def by_edit_type(cases: pd.DataFrame) -> pd.DataFrame:
    """One row per edit type. Columns: N, model baseline, human strict, human lenient."""
    ed = cases[cases["edited"]]
    rows = {}
    for etype, label in _TYPE_LABELS.items():
        sub = ed[ed["edit_type"] == etype]
        if len(sub):
            n = len(sub)
            rows[label] = {
                "N": n,
                "Model acc on #1 edits": _pct(int(sub["model_ok"].sum()), n),
                "Human acc (strict)": _pct(int(sub["strict_ok"].sum()), n),
                "Human acc (lenient)": _pct(int(sub["lenient_ok"].sum()), n),
            }
    return pd.DataFrame.from_dict(rows, orient="index")
