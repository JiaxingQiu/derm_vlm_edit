"""Score physician top-1 changes against MIDAS pathology.

The physician's top-1 is resolved by ``AnnotationExport``: the slot ranked
first in ``diagnosis_order``, after any replacement written in that slot.

Strict:  rule-based label equals pathology label at the chosen granularity.
Lenient: same, except a free text already judged by GPT-5.4 as a reasonable
         name for the pathology class also counts.

Usage::

    from text_norm.utils import AccuracyScorer

    scorer = AccuracyScorer(ds, export)       # MIDASDataset + AnnotationExport
    cases = scorer.load_cases("y16")          # or "y_mid", "y3"
    scorer.summary(cases, by="model")
    scorer.by_edit_type(cases)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd

from ..text_norm.taxonomy import normalize, to_y16, to_y3, to_y_mid


def _pct(c: int, n: int) -> str:
    return f"{c / n * 100:.1f}%" if n else "—"


def _blank(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


class AccuracyScorer:
    """Score physician edits against biopsy ground truth.

    Parameters
    ----------
    ds : MIDASDataset
        Provides ground-truth labels via ``ds.gt()``, ``ds.gt_y3()``, etc.
    export : AnnotationExport
        Provides annotations, reviews, and slot text.
    judgments_path : Path or str, optional
        Path to ``llm_judgments.json`` for lenient scoring.  If omitted,
        lenient mode falls back to strict.
    """

    def __init__(self, ds, export, judgments_path=None):
        self._ds = ds
        self._export = export
        self._judgments = {}
        if judgments_path and Path(judgments_path).exists():
            self._judgments = json.loads(Path(judgments_path).read_text())

    # ── Resolution-generic helpers ───────────────────────────────────

    @staticmethod
    def _to_label(text: str, resolution: str) -> Optional[str]:
        """Normalize free text and return the label at the requested grain."""
        if not text:
            return None
        nd = normalize(text)
        return getattr(nd, resolution, None) if nd else None

    def _gt(self, resolution: str) -> dict:
        """Ground-truth map at any resolution."""
        by_case = self._ds.by_case()
        return {cid: info[resolution] for cid, info in by_case.items()}

    def _lenient(self, text: str, rule, gt_y16: str):
        """Promote a strict-miss to a match if GPT-5.4 judged it reasonable."""
        if gt_y16 is None or rule == gt_y16:
            return rule
        verdict = self._judgments.get(f"{text}||{gt_y16}")
        if verdict and verdict.get("match"):
            return gt_y16
        return rule

    # ── Main loader ──────────────────────────────────────────────────

    def load_cases(self, resolution: str = "y16") -> pd.DataFrame:
        """Completed reviews scored at the requested granularity.

        Works for ``"y16"``, ``"y_mid"``, or ``"y3"``.  A changed review
        whose top-1 does not map to a label at that grain is dropped, so
        model-alone and after-edit accuracy use the same cases.

        Returns a DataFrame with columns: case_id, login_id, annotator,
        model, edited, model_ok, strict_ok, lenient_ok, model_top3_ok,
        after_top3_ok, after_top3_lenient_ok, edit_type, etc.
        """
        gt_map = self._gt(resolution)
        gt_y16_map = self._ds.gt()  # always needed for lenient judgments

        df = self._export.annotations()
        df[f"gt_{resolution}"] = df["case_id"].map(gt_map)
        df["gt_y16"] = df["case_id"].map(gt_y16_map)
        df[f"model_{resolution}"] = df["model_top1"].map(
            lambda text: self._to_label(text, resolution)
        )
        df[f"physician_{resolution}"] = df["physician_top1"].map(
            lambda text: self._to_label(text, resolution)
        )

        gt_col = f"gt_{resolution}"
        mod_col = f"model_{resolution}"
        phy_col = f"physician_{resolution}"

        keep = df[gt_col].notna() & df[mod_col].notna()
        unscorable = df["changed"] & df[phy_col].isna()
        cases = df[keep & ~unscorable].copy()

        cases["annotator"] = cases["login_id"].map(self._export.short_name)
        cases["edited"] = cases["changed"]

        # top-1
        cases["model_ok"] = cases[mod_col] == cases[gt_col]
        cases["after_strict"] = cases[phy_col].where(
            cases["edited"], cases[mod_col]
        )
        cases["strict_ok"] = cases["after_strict"] == cases[gt_col]

        # lenient: promote via GPT-5.4 y16 judgments
        promoted = pd.Series(
            [
                bool(
                    edited
                    and gold16
                    and (self._judgments.get(f"{text}||{gold16}") or {}).get("match")
                )
                for text, gold16, edited in zip(
                    cases["physician_top1"], cases["gt_y16"], cases["edited"]
                )
            ],
            index=cases.index,
        )
        cases["lenient_ok"] = cases["strict_ok"] | promoted

        # top-3: any of the 3 slots correct
        rows = cases.to_dict("records")
        model_top3, phys_top3, phys_top3_lenient = [], [], []
        for r in rows:
            gold = r[gt_col]
            gold16 = r["gt_y16"]

            # model top-3
            m3 = any(
                self._to_label(_blank(r[f"diag_{i}_name"]), resolution) == gold
                for i in (1, 2, 3)
            )

            # physician top-3
            texts = [self._export.slot_text(r, i) for i in (1, 2, 3)]
            labels = [self._to_label(t, resolution) for t in texts]
            p3 = any(lab == gold for lab in labels)

            # physician top-3 lenient (promote via y16 judgments)
            if gold16:
                lenient_y16s = [
                    self._lenient(t, normalize(t).y16, gold16) for t in texts
                ]
                p3_len = any(
                    self._to_label(v, resolution) == gold
                    for v in lenient_y16s
                    if v is not None
                )
            else:
                p3_len = p3

            model_top3.append(m3)
            phys_top3.append(p3 if r["edited"] else m3)
            phys_top3_lenient.append(p3_len if r["edited"] else m3)

        cases["model_top3_ok"] = model_top3
        cases["after_top3_ok"] = phys_top3
        cases["after_top3_lenient_ok"] = phys_top3_lenient

        return cases

    # ── Table builders ───────────────────────────────────────────────

    @staticmethod
    def summary(
        cases: pd.DataFrame,
        by: str = "model",
        mode: str = "strict",
    ) -> pd.DataFrame:
        """One row per group of *by*, with 'All' first."""
        ok = "strict_ok" if mode == "strict" else "lenient_ok"
        top3 = "after_top3_ok" if mode == "strict" else "after_top3_lenient_ok"

        def _overview(g: pd.DataFrame) -> dict:
            ed = g[g["edited"]]
            n, ne = len(g), len(ed)
            fixed = int((~ed["model_ok"] & ed[ok]).sum())
            broke = int((ed["model_ok"] & ~ed[ok]).sum())
            return {
                "#1 Edits": ne,
                "Model acc on #1 edits": _pct(int(ed["model_ok"].sum()), ne),
                "Human acc on #1 edits": _pct(int(ed[ok].sum()), ne),
                "Fixed / Broke": f"{fixed} / {broke}",
                "All": n,
                "Model top-1 acc on all": _pct(int(g["model_ok"].sum()), n),
                "After edit top-1 acc on all": _pct(int(g[ok].sum()), n),
                "Model top-3 acc on all": _pct(int(g["model_top3_ok"].sum()), n),
                "After edit top-3 acc on all": _pct(int(g[top3].sum()), n),
            }

        rows = {"All": _overview(cases)}
        rows.update({k: _overview(g) for k, g in cases.groupby(by)})
        return pd.DataFrame.from_dict(rows, orient="index")

    _TYPE_LABELS = {
        "reordered": "Reordered top-1",
        "replaced": "Replaced top-1",
        "reordered_and_replaced": "Reordered + replaced",
    }

    @staticmethod
    def by_edit_type(cases: pd.DataFrame) -> pd.DataFrame:
        """One row per edit type: N, model baseline, human strict, human lenient."""
        ed = cases[cases["edited"]]
        rows = {}
        for etype, label in AccuracyScorer._TYPE_LABELS.items():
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
