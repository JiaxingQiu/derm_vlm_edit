"""Residual editors for a frozen embedding and a spurious label matrix.

Every method is fit on the train split only. Diagnosis labels are not an input.

* ``ols`` subtracts a linear prediction of the embedding from the labels.
* ``mlp`` subtracts a small network's prediction of the embedding.
* ``inlp`` projects out directions in the embedding that predict the labels.
* ``leace`` applies the closed-form linear erasure of those labels.
"""

from __future__ import annotations

import numpy as np


def fit_ols(embeddings: np.ndarray, labels: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Least-squares map ``W`` of shape ``(k + 1, d)``, intercept in row 0."""
    z, s, train = _checked(embeddings, labels, train)
    if int(train.sum()) < s.shape[1] + 1:
        raise ValueError(
            f"Need at least {s.shape[1] + 1} train rows to fit {s.shape[1]} labels plus an intercept, "
            f"got {int(train.sum())}"
        )
    design = np.concatenate([np.ones((len(s), 1)), s], axis=1)
    weight, *_ = np.linalg.lstsq(design[train], z[train], rcond=None)
    return weight.astype(np.float32)


def apply_ols(embeddings: np.ndarray, labels: np.ndarray, weight: np.ndarray) -> np.ndarray:
    design = np.concatenate([np.ones((len(labels), 1)), np.asarray(labels, dtype=np.float64)], axis=1)
    residual = np.asarray(embeddings, dtype=np.float64) - design @ np.asarray(weight, dtype=np.float64)
    return residual.astype(np.float32)


def fit_leace(embeddings: np.ndarray, labels: np.ndarray, train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(M, mean)`` for the affine LEACE eraser.

    ``residual = z - (z - mean) @ M``. On the train rows this makes the
    residual linearly unpredictable from the spurious labels.
    """
    z, s, train = _checked(embeddings, labels, train)
    x = z[train]
    concept = s[train]
    mean = x.mean(axis=0)
    concept_mean = concept.mean(axis=0)
    x_centered = x - mean
    concept_centered = concept - concept_mean
    scale = max(len(x), 1)
    sigma_xx = (x_centered.T @ x_centered) / scale
    sigma_xz = (x_centered.T @ concept_centered) / scale
    sigma_xx_inv = np.linalg.pinv(sigma_xx, rcond=1e-5)
    gram = sigma_xz.T @ sigma_xx_inv @ sigma_xz
    eraser = sigma_xz @ np.linalg.pinv(gram, rcond=1e-5) @ sigma_xz.T @ sigma_xx_inv
    return eraser.astype(np.float32), mean.astype(np.float32)


def apply_leace(embeddings: np.ndarray, eraser: np.ndarray, mean: np.ndarray) -> np.ndarray:
    z = np.asarray(embeddings, dtype=np.float64)
    centered = z - np.asarray(mean, dtype=np.float64)
    residual = z - centered @ np.asarray(eraser, dtype=np.float64)
    return residual.astype(np.float32)


def fit_inlp(
    embeddings: np.ndarray,
    labels: np.ndarray,
    train: np.ndarray,
    *,
    n_iter: int = 5,
    min_r2: float = 0.01,
) -> np.ndarray:
    """Directions to project out, shape ``(n_directions, d)``.

    Each spurious column is regressed on the current embedding. A direction
    is kept while that column stays linearly predictable, then removed.
    """
    z, s, train = _checked(embeddings, labels, train)
    current = z[train].copy()
    concepts = s[train]
    directions = []
    for column in range(concepts.shape[1]):
        target = concepts[:, column]
        target = target - target.mean()
        if float(np.dot(target, target)) <= 1e-12:
            continue
        for _ in range(max(int(n_iter), 1)):
            design = np.concatenate([np.ones((len(current), 1)), current], axis=1)
            coef, *_ = np.linalg.lstsq(design, target, rcond=None)
            direction = coef[1:]
            norm = float(np.linalg.norm(direction))
            prediction = design @ coef
            total = float(np.dot(target, target))
            residual = target - prediction
            r2 = 1.0 - float(np.dot(residual, residual)) / total
            if norm < 1e-8 or r2 < min_r2:
                break
            direction = direction / norm
            directions.append(direction.astype(np.float64))
            current = current - (current @ direction)[:, None] * direction
    width = z.shape[1]
    if not directions:
        return np.zeros((0, width), dtype=np.float32)
    return np.stack(directions).astype(np.float32)


def apply_inlp(embeddings: np.ndarray, directions: np.ndarray) -> np.ndarray:
    out = np.asarray(embeddings, dtype=np.float64).copy()
    for direction in np.asarray(directions, dtype=np.float64):
        out = out - (out @ direction)[:, None] * direction
    return out.astype(np.float32)


def fit_mlp(
    embeddings: np.ndarray,
    labels: np.ndarray,
    train: np.ndarray,
    val: np.ndarray,
    *,
    device: str = "cpu",
    epochs: int = 100,
    patience: int = 15,
    lr: float = 1e-3,
    hidden: int = 64,
    seed: int = 42,
) -> dict:
    """Train a small network to predict the embedding from the spurious labels.

    Returns tensors and the train-set label mean and scale needed at apply time.
    """
    import torch
    import torch.nn as nn

    z, s, train = _checked(embeddings, labels, train)
    val = np.asarray(val, dtype=bool)
    if val.shape != (len(z),):
        raise ValueError("val mask must have one entry per row")
    mean = s[train].mean(axis=0)
    scale = s[train].std(axis=0)
    scale = np.where(scale < 1e-6, 1.0, scale)
    features = (s - mean) / scale
    torch.manual_seed(seed)
    model = _MLP(s.shape[1], z.shape[1], hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    x_train = torch.tensor(features[train], dtype=torch.float32, device=device)
    y_train = torch.tensor(z[train], dtype=torch.float32, device=device)
    x_val = torch.tensor(features[val], dtype=torch.float32, device=device)
    y_val = torch.tensor(z[val], dtype=torch.float32, device=device)
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    best_val = float("inf")
    wait = 0
    for _epoch in range(max(int(epochs), 1)):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x_train), y_train)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(x_val), y_val)) if len(x_val) else float(loss.detach())
        if val_loss < best_val:
            best_val = val_loss
            wait = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            wait += 1
            if patience > 0 and wait >= patience:
                break
    return {
        "state": best_state,
        "mean": mean.astype(np.float32),
        "scale": scale.astype(np.float32),
        "hidden": int(hidden),
        "in_dim": int(s.shape[1]),
        "out_dim": int(z.shape[1]),
    }


def apply_mlp(embeddings: np.ndarray, labels: np.ndarray, blob: dict, *, device: str = "cpu") -> np.ndarray:
    import torch

    model = _MLP(blob["in_dim"], blob["out_dim"], blob["hidden"]).to(device)
    model.load_state_dict(blob["state"])
    model.eval()
    features = (np.asarray(labels, dtype=np.float64) - blob["mean"]) / blob["scale"]
    with torch.no_grad():
        predicted = model(torch.tensor(features, dtype=torch.float32, device=device))
    residual = np.asarray(embeddings, dtype=np.float64) - predicted.detach().cpu().numpy()
    return residual.astype(np.float32)


class _MLP:
    """Built lazily so importing this module does not require a network class at type check."""

    def __new__(cls, in_dim: int, out_dim: int, hidden: int):
        import torch.nn as nn

        return nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )


def _checked(embeddings: np.ndarray, labels: np.ndarray, train: np.ndarray):
    z = np.asarray(embeddings, dtype=np.float64)
    s = np.asarray(labels, dtype=np.float64)
    train = np.asarray(train, dtype=bool)
    if z.ndim != 2 or s.ndim != 2 or len(z) != len(s):
        raise ValueError("embeddings and labels must be aligned 2D arrays")
    if train.shape != (len(z),):
        raise ValueError("train mask must have one entry per row")
    if int(train.sum()) < 2:
        raise ValueError("need at least two train rows")
    return z, s, train
