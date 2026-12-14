"""Retrieval accuracy and copy success rate from saved case records.

Works on any list of case dicts that contain ``human_answer`` (or ``y16``),
``retrieved_fact``, ``pred``, and ``correct``. Both metrics can be computed
from JSONs already on disk — no GPU needed.

    from retrieval_diagnostics import diagnostics
    diag = diagnostics(payload["cases"])
    # diag = {"n_retrieval_ok": 55, "retrieval_accuracy": 0.92,
    #         "n_copy_ok": 50, "copy_rate": 0.91}
"""

from __future__ import annotations

from data_engineering.normalize_dx import normalize


def _answer_key(case: dict) -> str:
    """Best available ground-truth label for a case."""
    for key in ("human_answer", "y16", "human_y16"):
        value = (case.get(key) or "").strip()
        if value:
            return value
    return ""


def _fact_contains_answer(fact: str, answer: str) -> bool:
    if not fact or not answer:
        return False
    fact_lower = fact.lower()
    answer_lower = answer.lower()
    if answer_lower in fact_lower:
        return True
    normed = normalize(answer)
    for variant in (normed.y16, normed.norm):
        if variant and variant.lower() in fact_lower:
            return True
    return False


def diagnostics(cases: list[dict]) -> dict:
    """Compute retrieval accuracy and copy success rate from case records.

    Returns a dict with:
        n_retrieval_ok     – cases whose retrieved fact contains the target label
        retrieval_accuracy – n_retrieval_ok / n
        n_copy_ok          – of correctly-retrieved, model output is correct
        copy_rate          – n_copy_ok / n_retrieval_ok  (None when denominator is 0)
    """
    if not cases:
        return {"n_retrieval_ok": 0, "retrieval_accuracy": None,
                "n_copy_ok": 0, "copy_rate": None}
    n = len(cases)
    n_ret_ok = 0
    n_copy_ok = 0
    for case in cases:
        answer = _answer_key(case)
        fact = case.get("retrieved_fact") or ""
        if _fact_contains_answer(fact, answer):
            n_ret_ok += 1
            if case.get("correct"):
                n_copy_ok += 1
    return {
        "n_retrieval_ok": n_ret_ok,
        "retrieval_accuracy": n_ret_ok / n if n else None,
        "n_copy_ok": n_copy_ok,
        "copy_rate": n_copy_ok / n_ret_ok if n_ret_ok else None,
    }
