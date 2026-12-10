"""Retrieval metrics for embedding evaluation — shared by every direction.

Three metrics, all macro-averaged over diagnoses:

* **P@K** — fraction of k nearest neighbors sharing the query's label.
* **R@K** — fraction of same-label items retrieved in the top k.
* **MAP@R** — mean average precision truncated at R (R = class count − 1).

One distance matrix, one neighbor sort. ``retrieval_metrics`` returns
everything the printers need.
"""

from __future__ import annotations

import numpy as np

_KS = (1, 5, 10)


def retrieval_metrics(
    embeddings: np.ndarray,
    labels: np.ndarray,
    ks: tuple[int, ...] = _KS,
) -> dict:
    """Full retrieval table, macro-averaged over diagnoses.

    Returns::

        {
            "P@1":  {"macro": float, "per_class": {label: float, ...}},
            "P@5":  ...,
            "R@1":  ...,
            "R@5":  ...,
            "MAP@R": {"macro": float, "per_class": {label: float, ...}},
        }
    """
    if len(embeddings) != len(labels):
        raise ValueError("embeddings and labels must have the same length")
    if len(labels) < 2:
        raise ValueError("need at least two images")
    distances = _l2(embeddings)
    np.fill_diagonal(distances, np.inf)
    ranked = np.argsort(distances, axis=1)
    diagnoses = sorted(set(labels.tolist()))
    n = len(labels)
    max_k = max(ks)

    scores: dict = {}

    for k in ks:
        take = min(int(k), n - 1)
        topk = ranked[:, :take]
        hits = np.array([[labels[j] == labels[i] for j in topk[i]] for i in range(n)])
        precision = hits.mean(axis=1)
        class_sizes = np.array([int((labels == labels[i]).sum()) - 1 for i in range(n)], dtype=np.float64)
        class_sizes = np.maximum(class_sizes, 1)
        recall = hits.sum(axis=1) / class_sizes
        scores[f"P@{k}"] = _macro(precision, labels, diagnoses)
        scores[f"R@{k}"] = _macro(recall, labels, diagnoses)

    ap = np.empty(n, dtype=np.float64)
    for i in range(n):
        r = int((labels == labels[i]).sum()) - 1
        if r < 1:
            ap[i] = 0.0
            continue
        neighbors = ranked[i, : min(r, n - 1)]
        relevant = np.array([labels[j] == labels[i] for j in neighbors])
        cumhits = np.cumsum(relevant).astype(np.float64)
        precision_at = cumhits / np.arange(1, len(relevant) + 1, dtype=np.float64)
        ap[i] = float((precision_at * relevant).sum()) / r
    scores["MAP@R"] = _macro(ap, labels, diagnoses)

    return scores


def diagnosis_consistency(
    embeddings: np.ndarray,
    labels: np.ndarray,
    ks: tuple[int, ...] = _KS,
) -> dict:
    """Legacy wrapper — returns the old format for callers that use it."""
    metrics = retrieval_metrics(embeddings, labels, ks)
    legacy: dict = {}
    for k in ks:
        key = f"P@{k}"
        if key in metrics:
            legacy[str(k)] = metrics[key]
    return legacy


def print_table(
    name: str,
    scope: str,
    rows: dict[str, dict],
    ks: tuple[int, ...] = _KS,
) -> None:
    """Print orig on top, then train / val / test.

    ``rows`` maps row names to their metrics dict.
    """
    order = [row for row in ("all", "orig", "train", "val", "test") if row in rows]
    if not order:
        return
    columns = []
    for k in ks:
        columns.append(f"P@{k}")
        columns.append(f"R@{k}")
    columns.append("MAP@R")
    present = [col for col in columns if any(col in rows[row] for row in order)]
    print(f"\n[{name}] {scope}")
    header = f"{'':>8}" + "".join(f"  {col:>7}" for col in present)
    print(header)
    for row in order:
        metrics = rows[row]
        line = f"{row:>8}"
        for col in present:
            val = metrics.get(col, {}).get("macro")
            line += f"  {val:7.3f}" if val is not None else f"  {'—':>7}"
        print(line)


def _macro(values: np.ndarray, labels: np.ndarray, diagnoses: list[str]) -> dict:
    per_class = {
        diagnosis: float(values[labels == diagnosis].mean())
        for diagnosis in diagnoses
    }
    return {
        "macro": float(np.mean(list(per_class.values()))),
        "per_class": per_class,
    }


def _l2(embeddings: np.ndarray) -> np.ndarray:
    x = np.asarray(embeddings, dtype=np.float32)
    square = np.sum(x * x, axis=1, keepdims=True)
    dist = square + square.T - 2 * (x @ x.T)
    np.maximum(dist, 0, out=dist)
    return np.sqrt(dist)
