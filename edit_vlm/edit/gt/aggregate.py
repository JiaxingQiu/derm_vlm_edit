#!/usr/bin/env python3
"""Mean and sample standard deviation across bootstrap draws.

    python aggregate.py
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

GT_ROOT = Path(__file__).resolve().parent          # edit_vlm/edit/gt/
EDITING = GT_ROOT.parent                           # edit_vlm/edit/
sys.path.insert(0, str(GT_ROOT))
if str(EDITING / "shared") not in sys.path:
    sys.path.insert(0, str(EDITING / "shared"))

import settings as S
from retrieval_diagnostics import diagnostics as _diag

# metric, folder, file stem, numerator field, denominator field
COLUMNS = (
    ("Reliability", "perturb", "reliability", "n_correct", "n"),
    ("Text generality", "perturb", "text_generality", "n_correct", "n"),
    ("Image generality", "perturb", "image_generality", "n_correct", "n"),
    ("OOD generality", "ood", "generality", "n_fixed", "n_orig_wrong"),
    ("OOD locality", "ood", "generality", "n_kept", "n_orig_correct"),
    ("OOD accuracy before", "ood", "generality", "n_correct_before", "n"),
    ("OOD accuracy after", "ood", "generality", "n_correct", "n"),
)

# Diagnostic columns derived from case-level data.
# (display name, folder, file stem, field from diagnostics())
DIAG_COLUMNS = (
    ("Retrieval acc (reliability)", "perturb", "reliability", "retrieval_accuracy"),
    ("Copy rate (reliability)", "perturb", "reliability", "copy_rate"),
    ("Retrieval acc (text gen)", "perturb", "text_generality", "retrieval_accuracy"),
    ("Copy rate (text gen)", "perturb", "text_generality", "copy_rate"),
    ("Retrieval acc (image gen)", "perturb", "image_generality", "retrieval_accuracy"),
    ("Copy rate (image gen)", "perturb", "image_generality", "copy_rate"),
    ("Copy rate (OOD)", "ood", "generality", "copy_rate"),
)


def _rate(payload, num_key, den_key):
    if not payload or payload.get(den_key) in (None, 0):
        return None
    if payload.get(num_key) is None:
        return None
    return payload[num_key] / payload[den_key], payload[num_key], payload[den_key]


def _read(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _root(scaler_dataset: str | None = None, base: Path | None = None) -> Path:
    if base is not None:
        return Path(base)
    return S.results_base(scaler_dataset)


def _draws(model_short: str, p: int, scaler_dataset: str | None = None, base: Path | None = None):
    root = _root(scaler_dataset, base) / model_short / f"p{int(p)}"
    if not root.is_dir():
        return []
    return sorted(path for path in root.iterdir() if path.is_dir() and path.name.startswith("b"))


def collect(scaler_dataset: str | None = None, base: Path | None = None):
    rows = []
    root = _root(scaler_dataset, base)
    if not root.is_dir():
        return rows
    models = sorted(path.name for path in root.iterdir() if path.is_dir())
    for model_short in models:
        p_dirs = sorted(
            (path for path in (root / model_short).iterdir() if path.is_dir() and path.name.startswith("p")),
            key=lambda path: float(path.name[1:]),
        )
        for p_dir in p_dirs:
            p = int(float(p_dir.name[1:]))
            draws = _draws(model_short, p, scaler_dataset, root)
            for metric, folder, stem, num_key, den_key in COLUMNS:
                rates, nums, dens = [], [], []
                for draw in draws:
                    payload = _read(draw / folder / f"{stem}__{S.USER}__{model_short}.json")
                    parsed = _rate(payload, num_key, den_key)
                    if parsed is None:
                        continue
                    rate, num, den = parsed
                    rates.append(rate)
                    nums.append(num)
                    dens.append(den)
                if not rates:
                    continue
                std = statistics.stdev(rates) if len(rates) >= 2 else 0.0
                rows.append({
                    "model": model_short,
                    "p": p,
                    "metric": metric,
                    "mean": statistics.mean(rates),
                    "std": std,
                    "n_draws": len(rates),
                    "mean_numerator": statistics.mean(nums),
                    "mean_denominator": statistics.mean(dens),
                })
    return rows


def _get_diag(payload, field):
    """Get a diagnostic field, computing from case data if not in summary."""
    if payload is None:
        return None
    value = payload.get(field)
    if value is not None:
        return value
    cases = payload.get("cases")
    if not cases:
        return None
    d = _diag(cases)
    return d.get(field)


def collect_diagnostics(scaler_dataset: str | None = None, base: Path | None = None):
    """Collect retrieval accuracy and copy success rate across draws."""
    rows = []
    root = _root(scaler_dataset, base)
    if not root.is_dir():
        return rows
    models = sorted(p.name for p in root.iterdir() if p.is_dir())
    for model_short in models:
        p_dirs = sorted(
            (p for p in (root / model_short).iterdir() if p.is_dir() and p.name.startswith("p")),
            key=lambda p: float(p.name[1:]),
        )
        for p_dir in p_dirs:
            p = int(float(p_dir.name[1:]))
            draws = _draws(model_short, p, scaler_dataset, root)
            for diag_name, folder, stem, field in DIAG_COLUMNS:
                values = []
                for draw in draws:
                    payload = _read(draw / folder / f"{stem}__{S.USER}__{model_short}.json")
                    val = _get_diag(payload, field)
                    if val is not None:
                        values.append(val)
                if not values:
                    continue
                std = statistics.stdev(values) if len(values) >= 2 else 0.0
                rows.append({
                    "model": model_short,
                    "p": p,
                    "metric": diag_name,
                    "mean": statistics.mean(values),
                    "std": std,
                    "n_draws": len(values),
                })
    return rows


def _fmt(row):
    return (
        f"{row['mean']:.4f} ± {row['std']:.4f}  "
        f"({row['mean_numerator']:.1f}/{row['mean_denominator']:.1f}, n={row['n_draws']})"
    )


def main():
    rows = collect()
    out = S.results_base() / "report.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "model", "p", "metric", "mean", "std", "n_draws",
            "mean_numerator", "mean_denominator",
        ])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")
    current = None
    for row in rows:
        key = (row["model"], row["p"])
        if key != current:
            current = key
            print(f"\n{row['model']}  p={row['p']}")
        print(f"  {row['metric']:<22} {_fmt(row)}")


if __name__ == "__main__":
    main()
