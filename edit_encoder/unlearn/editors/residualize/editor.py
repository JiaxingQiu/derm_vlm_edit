"""Residual editor.

``residualize_ols``, ``residualize_mlp``, ``residualize_inlp``, and
``residualize_leace`` all read the same spurious labels. The name selects
how the spurious component is removed. Diagnosis labels are used only when
the residual is scored.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[4]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from edit_encoder.shared.cache import run_dir, save_embeddings
from edit_encoder.shared.eval import diagnosis_consistency
from edit_encoder.shared.split import get_split
from edit_encoder.unlearn.data import images, spurious_labels
from edit_encoder.unlearn.editors.residualize.fit import (
    apply_inlp,
    apply_leace,
    apply_mlp,
    apply_ols,
    fit_inlp,
    fit_leace,
    fit_mlp,
    fit_ols,
)
from edit_encoder.unlearn.train import _device

_KS = (5, 10, 20)
METHODS = ("ols", "mlp", "inlp", "leace")


class ResidualizeEditor:
    direction = "unlearn"

    def __init__(self, method: str = "ols"):
        method = method.lower().strip()
        if method not in METHODS:
            raise ValueError(f"Unknown residual method {method!r}. Expected one of {METHODS}")
        self.method = method
        self.name = f"residualize_{method}"

    def fit(
        self,
        *,
        encoder: str = "panderm",
        seed: int = 42,
        device: str | None = None,
        labels: str | Path | None = None,
        batch_size: int = 32,
        eval_batch: int | None = None,
        overwrite: bool = False,
        mlp_epochs: int = 100,
        mlp_patience: int = 15,
        mlp_lr: float = 1e-3,
        mlp_hidden: int = 64,
        inlp_iters: int = 5,
        **_ignored,
    ) -> Path:
        encoder = encoder.lower().strip()
        device = _device(device)
        frame, matrix = _align(labels)
        embeddings = _frozen(
            encoder,
            frame,
            device=device,
            batch_size=eval_batch or batch_size,
            overwrite=overwrite,
        )
        values = matrix.to_numpy(dtype=np.float64)
        split = get_split(seed)
        train = _mask(frame, split["train"])
        val = _mask(frame, split["val"])
        folder = run_dir(self.direction, f"{self.name}-{encoder}")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "eraser.npz"
        payload = {
            "method": np.asarray(self.method),
            "columns": np.asarray(list(matrix.columns)),
            "case_ids": frame["case_id"].astype(str).to_numpy(),
        }
        if self.method == "ols":
            payload["W"] = fit_ols(embeddings, values, train)
        elif self.method == "leace":
            eraser, mean = fit_leace(embeddings, values, train)
            payload["M"] = eraser
            payload["mean"] = mean
        elif self.method == "inlp":
            payload["directions"] = fit_inlp(embeddings, values, train, n_iter=inlp_iters)
        elif self.method == "mlp":
            trained = fit_mlp(
                embeddings,
                values,
                train,
                val,
                device=device,
                epochs=mlp_epochs,
                patience=mlp_patience,
                lr=mlp_lr,
                hidden=mlp_hidden,
                seed=seed,
            )
            import torch

            torch.save(trained["state"], folder / "mlp.pt")
            payload["mean"] = trained["mean"]
            payload["scale"] = trained["scale"]
            payload["hidden"] = np.asarray(trained["hidden"])
            payload["in_dim"] = np.asarray(trained["in_dim"])
            payload["out_dim"] = np.asarray(trained["out_dim"])
        np.savez(path, **payload)
        print(
            f"[{self.name}] fit {matrix.shape[1]} labels on {int(train.sum())} train images "
            f"→ {path}"
        )
        return path

    def apply(
        self,
        checkpoint: Path | None = None,
        *,
        encoder: str = "panderm",
        seed: int = 42,
        device: str | None = None,
        labels: str | Path | None = None,
        batch_size: int = 32,
        eval_batch: int | None = None,
        ks: tuple[int, ...] = _KS,
        **_ignored,
    ) -> dict:
        device = _device(device)
        del batch_size, eval_batch
        encoder = encoder.lower().strip()
        path = Path(checkpoint) if checkpoint else run_dir(self.direction, f"{self.name}-{encoder}") / "eraser.npz"
        blob = np.load(path, allow_pickle=True)
        columns = [str(column) for column in blob["columns"].tolist()]
        frame = _frame_for(blob["case_ids"].astype(str))
        matrix = spurious_labels(labels).loc[frame["case_id"].astype(str), columns]
        frozen = _load_frozen(encoder, frame["case_id"].astype(str).tolist())
        values = matrix.to_numpy(dtype=np.float64)
        method = str(blob["method"])
        residual = _erase(method, frozen, values, blob, path.parent, device)
        diagnoses = _y16(frame)
        split = get_split(seed)
        masks = {part: _mask(frame, split[part]) for part in ("train", "val", "test")}
        after = {
            part: diagnosis_consistency(residual[masks[part]], diagnoses[masks[part]], ks)
            for part in ("train", "val", "test")
            if int(masks[part].sum()) > 1
        }
        before = diagnosis_consistency(frozen[masks["test"]], diagnoses[masks["test"]], ks)
        save_embeddings(
            self.direction,
            f"{self.name}-{encoder}",
            "dscope",
            residual,
            frame["case_id"].astype(str).tolist(),
            meta={"base": encoder, "editor": self.name, "method": method, "checkpoint": str(path)},
        )
        r2 = _r2(frozen, residual)
        confound = _confound(
            spurious_labels(labels).loc[frame["case_id"].astype(str)],
            diagnoses,
        )
        report = {
            "encoder": encoder,
            "name": f"{self.name}-{encoder}",
            "method": method,
            "n": int(len(frame)),
            "n_labels": int(len(blob["columns"])),
            "labels": [str(column) for column in blob["columns"]],
            "seed": int(seed),
            "r2": float(r2),
            "confound": confound,
            "before": {"test": before},
            "after": after,
        }
        _print(report, ks)
        out = path.parent / "knn.json"
        out.write_text(json.dumps(report, indent=2))
        print(f"[residualize] saved {out}")
        return report


def _erase(method: str, frozen: np.ndarray, values: np.ndarray, blob, folder: Path, device: str) -> np.ndarray:
    if method == "ols":
        return apply_ols(frozen, values, blob["W"])
    if method == "leace":
        return apply_leace(frozen, blob["M"], blob["mean"])
    if method == "inlp":
        return apply_inlp(frozen, blob["directions"])
    if method == "mlp":
        import torch

        return apply_mlp(
            frozen,
            values,
            {
                "state": torch.load(folder / "mlp.pt", map_location=device, weights_only=True),
                "mean": blob["mean"],
                "scale": blob["scale"],
                "hidden": int(blob["hidden"]),
                "in_dim": int(blob["in_dim"]),
                "out_dim": int(blob["out_dim"]),
            },
            device=device,
        )
    raise ValueError(f"Unknown residual method {method!r}")


def _align(labels: str | Path | None) -> tuple[object, object]:
    matrix = spurious_labels(labels)
    frame = images()
    frame["case_id"] = frame["case_id"].astype(str)
    frame = frame.loc[frame["case_id"].isin(matrix.index)].copy()
    frame = frame.sort_values("case_id").reset_index(drop=True)
    matrix = matrix.loc[frame["case_id"]].reset_index(drop=True)
    return frame, matrix


def _frame_for(case_ids: np.ndarray) -> object:
    frame = images()
    frame["case_id"] = frame["case_id"].astype(str)
    order = [str(case_id) for case_id in case_ids]
    by_id = frame.drop_duplicates("case_id").set_index("case_id")
    missing = [case_id for case_id in order if case_id not in by_id.index]
    if missing:
        raise FileNotFoundError(f"{len(missing)} residualized ids are not in the image table, first: {missing[0]}")
    return by_id.loc[order].reset_index()


def _y16(frame: object) -> np.ndarray:
    """Diagnosis labels for scoring only. Not used to fit W."""
    from utils.cases import cases

    diagnoses = cases("dscope")
    diagnoses["case_id"] = diagnoses["case_id"].astype(str)
    by_id = diagnoses.drop_duplicates("case_id").set_index("case_id")["y16"].astype(str)
    return frame["case_id"].astype(str).map(by_id).to_numpy()


def _mask(frame: object, ids: list[str]) -> np.ndarray:
    held = set(ids)
    stems = frame["case_id"].astype(str)
    paths = frame["path"].map(lambda path: Path(path).stem)
    return (stems.isin(held) | paths.isin(held)).to_numpy()


def _frozen(encoder: str, frame: object, *, device: str, batch_size: int, overwrite: bool) -> np.ndarray:
    ids = frame["case_id"].astype(str).tolist()
    cached = None if overwrite else _load_frozen(encoder, ids, required=False)
    if cached is not None:
        print(f"[residualize] reusing frozen {encoder} embeddings ({len(ids)})")
        return cached
    from reasonedit.encoders import get_image_encoder
    from reasonedit.encoders.images import load_rgb

    model = get_image_encoder(encoder, device=device)
    rows = []
    step = max(int(batch_size), 1)
    paths = frame["path"].tolist()
    print(f"[residualize] encoding {len(paths)} images with frozen {encoder}")
    for start in range(0, len(paths), step):
        batch = [load_rgb(path) for path in paths[start:start + step]]
        rows.append(model.encode(batch).detach().cpu().numpy().astype(np.float32))
        for image in batch:
            image.close()
        print(f"[residualize] {min(start + step, len(paths))}/{len(paths)}", flush=True)
    embeddings = np.concatenate(rows, axis=0)
    folder = run_dir("unlearn", f"frozen-{encoder}")
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "frozen_embeddings.npy", embeddings)
    np.save(folder / "frozen_case_ids.npy", np.asarray(ids))
    return embeddings


def _load_frozen(encoder: str, case_ids: list[str], *, required: bool = True) -> np.ndarray | None:
    folder = run_dir("unlearn", f"frozen-{encoder}")
    emb_path = folder / "frozen_embeddings.npy"
    id_path = folder / "frozen_case_ids.npy"
    if not emb_path.is_file() or not id_path.is_file():
        if required:
            raise FileNotFoundError(f"No frozen embeddings at {folder}. Fit the residual editor first.")
        return None
    cached_ids = [str(case_id) for case_id in np.load(id_path, allow_pickle=True).tolist()]
    embeddings = np.load(emb_path)
    if cached_ids == list(case_ids):
        return embeddings
    index = {case_id: i for i, case_id in enumerate(cached_ids)}
    missing = [case_id for case_id in case_ids if case_id not in index]
    if missing:
        if required:
            raise FileNotFoundError(f"Frozen cache is missing {len(missing)} ids, first: {missing[0]}")
        return None
    return embeddings[[index[case_id] for case_id in case_ids]]


def _r2(frozen: np.ndarray, residual: np.ndarray) -> float:
    """Fraction of total embedding variance explained by the spurious labels."""
    ss_tot = float(np.sum((frozen - frozen.mean(axis=0)) ** 2))
    ss_res = float(np.sum((residual - residual.mean(axis=0)) ** 2))
    if ss_tot == 0:
        return 0.0
    return 1.0 - ss_res / ss_tot


def _confound(matrix, diagnoses: np.ndarray) -> dict:
    """Per-label Cramér's V with diagnosis (how confounded is each label)."""
    results = {}
    for column in matrix.columns:
        values = matrix[column].to_numpy()
        if np.nanstd(values) == 0:
            results[str(column)] = 0.0
            continue
        binary = (values > np.nanmedian(values)).astype(int)
        results[str(column)] = float(_cramers_v(binary, diagnoses))
    return results


def _cramers_v(x: np.ndarray, y: np.ndarray) -> float:
    """Cramér's V association between two categorical arrays."""
    labels_x = np.unique(x)
    labels_y = np.unique(y)
    if len(labels_x) < 2 or len(labels_y) < 2:
        return 0.0
    table = np.zeros((len(labels_x), len(labels_y)), dtype=np.float64)
    ix = {v: i for i, v in enumerate(labels_x)}
    iy = {v: i for i, v in enumerate(labels_y)}
    for a, b in zip(x, y):
        table[ix[a], iy[b]] += 1
    n = float(table.sum())
    if n == 0:
        return 0.0
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / n
    expected = np.maximum(expected, 1e-10)
    chi2 = float(np.sum((table - expected) ** 2 / expected))
    k = min(len(labels_x), len(labels_y))
    if k <= 1:
        return 0.0
    return float(np.sqrt(chi2 / (n * (k - 1))))


def _print(report: dict, ks: tuple[int, ...]) -> None:
    after = report["after"]
    before = report["before"]["test"]
    parts = [part for part in ("train", "val", "test") if part in after]
    print(f"\n[{report['name']}] n={report['n']}  labels={report['n_labels']}")
    print(f"  R² (variance explained by spurious labels): {report['r2']:.4f}")
    if report.get("confound"):
        print("  Cramér's V (spurious × diagnosis confounding):")
        for label, v in sorted(report["confound"].items(), key=lambda kv: -kv[1]):
            print(f"    {label:<30s} {v:.3f}")
    header = f"{'k':>6}  {'orig':>8}" + "".join(f"  {part:>8}" for part in parts)
    print(header)
    for k in ks:
        row = f"{k:>6}  {before[str(k)]['macro']:8.3f}"
        for part in parts:
            row += f"  {after[part][str(k)]['macro']:8.3f}"
        print(row)
