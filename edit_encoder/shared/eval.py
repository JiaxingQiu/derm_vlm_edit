"""KNN diagnosis consistency — the shared evaluation metric for all directions.

For each query, the fraction of its L2 nearest neighbors that share its
diagnosis, at each k, macro-averaged over diagnoses.
"""

from __future__ import annotations

import numpy as np

_KS = (5, 10, 20)


def diagnosis_consistency(
    embeddings: np.ndarray,
    labels: np.ndarray,
    ks: tuple[int, ...] = _KS,
) -> dict:
    """Macro-averaged share of L2 neighbors with the query's diagnosis.

    The query itself is not a neighbor. Each diagnosis contributes equally.
    """
    if len(embeddings) != len(labels):
        raise ValueError("embeddings and labels must have the same length")
    if len(labels) < 2:
        raise ValueError("need at least two images")
    distances = _l2(embeddings)
    np.fill_diagonal(distances, np.inf)
    diagnoses = sorted(set(labels.tolist()))
    scores = {}
    farthest = len(labels) - 1
    for k in ks:
        take = min(int(k), farthest)
        purity = np.empty(len(labels), dtype=np.float64)
        for i in range(len(labels)):
            neighbors = np.argpartition(distances[i], take - 1)[:take]
            purity[i] = np.mean(labels[neighbors] == labels[i])
        per_class = {
            diagnosis: float(purity[labels == diagnosis].mean())
            for diagnosis in diagnoses
        }
        scores[str(k)] = {
            "macro": float(np.mean(list(per_class.values()))),
            "per_class": per_class,
        }
    return scores


def _l2(embeddings: np.ndarray) -> np.ndarray:
    x = np.asarray(embeddings, dtype=np.float32)
    square = np.sum(x * x, axis=1, keepdims=True)
    dist = square + square.T - 2 * (x @ x.T)
    np.maximum(dist, 0, out=dist)
    return np.sqrt(dist)
