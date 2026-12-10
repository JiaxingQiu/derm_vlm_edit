"""Neighbors, 2-D layout, and the diagnosis-versus-confounder check.

Neighbors always come from raw L2 in the full embedding, which is the
distance retrieval uses. The 2-D layout only places the points.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from .cases import META

LAYOUTS = ("umap", "tsne", "knn")


def knn(X: np.ndarray, k: int = 5):
    """Indices and raw L2 distances of the ``k`` nearest other rows."""
    k = min(int(k), len(X) - 1)
    if k < 1:
        raise ValueError("need at least two images")
    distances, indices = (
        NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(X).kneighbors(X)
    )
    return indices[:, 1:], distances[:, 1:]


def project(X: np.ndarray, method: str, *, seed: int = 0, k: int = 5, idx=None, dist=None) -> np.ndarray:
    """``umap``, ``tsne``, or a k-nearest-neighbor graph drawn with a spring layout."""
    method = method.strip().lower()
    if method == "umap":
        import umap

        return np.asarray(
            umap.UMAP(n_components=2, metric="euclidean", random_state=seed).fit_transform(X),
            dtype=np.float64,
        )
    if method == "tsne":
        from sklearn.manifold import TSNE

        perplexity = min(30, len(X) - 1)
        return TSNE(
            n_components=2, init="pca", random_state=seed, perplexity=perplexity,
        ).fit_transform(X)
    if method == "knn":
        return _spring(X, seed, k, idx, dist)
    raise ValueError(f"layout must be one of {LAYOUTS}, got {method!r}")


def purity(df: pd.DataFrame, idx: np.ndarray) -> pd.DataFrame:
    """Share of the k neighbors carrying the same label, next to the chance rate.

    Chance is the probability two random images share the label. A skin-type
    or patient row well above chance, with diagnosis near chance, means the
    embedding is grouping images by what retrieval should ignore.
    """
    rows = []
    n = len(df)
    for column in [name for name in (*META, "y_mid") if name in df.columns]:
        labels = df[column].astype(str).to_numpy()
        matched = labels[idx] == labels[:, None]
        counts = pd.Series(labels).value_counts().to_numpy()
        chance = float(np.sum((counts / n) ** 2))
        rate = float(matched.mean())
        rows.append({
            "attribute": column,
            "neighbor_match": rate,
            "chance": chance,
            "lift": rate / chance if chance else np.nan,
        })
    return pd.DataFrame(rows)


def _spring(X, seed, k, idx, dist) -> np.ndarray:
    import networkx as nx

    if idx is None or dist is None:
        idx, dist = knn(X, k)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(X)))
    for i, (neighbors, distances) in enumerate(zip(idx, dist)):
        for j, distance in zip(neighbors, distances):
            j = int(j)
            weight = 1.0 / (float(distance) + 1e-6)
            if graph.has_edge(i, j):
                graph[i][j]["weight"] = max(graph[i][j]["weight"], weight)
            else:
                graph.add_edge(i, j, weight=weight)
    pos = nx.spring_layout(
        graph, weight="weight", seed=seed, iterations=50,
        k=2 / np.sqrt(max(len(X), 1)),
    )
    return np.array([[pos[i][0], pos[i][1]] for i in range(len(X))], dtype=np.float64)
