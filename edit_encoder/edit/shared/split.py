"""One y16-stratified dermoscopy split for every edit_encoder method.

Labeled images are divided 60% train, 20% val, 20% test, per diagnosis.
``unknown`` is left out of all three. A diagnosis with a single image stays
in train. A diagnosis with two images puts one in train and one in test.
The ids are written once and reused, so every baseline sees the same test set.

    from edit_encoder.edit.shared.split import get_split
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_VIZ = _REPO / "run" / "viz_encoder"
if str(_VIZ) not in sys.path:
    sys.path.insert(0, str(_VIZ))

SPLIT_DIR = Path(__file__).resolve().parent / "splits"
RATIOS = (0.6, 0.2, 0.2)


def get_split(seed: int = 42) -> dict[str, list[str]]:
    """Train, val, and test case ids. Builds the file on the first call."""
    path = _path(seed)
    if not path.is_file():
        frame = _cases()
        split = build_split(frame, seed=seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(split, indent=2))
        print(f"[split] saved {path}")
    return json.loads(path.read_text())


def build_split(frame, seed: int = 42) -> dict:
    """Stratify ``frame`` by ``y16``. ``frame`` needs ``case_id`` and ``y16``."""
    rng = np.random.default_rng(seed)
    known = frame.loc[frame["y16"].astype(str) != "unknown"].copy()
    buckets = {"train": [], "val": [], "test": []}
    counts = {}
    for label in sorted(known["y16"].astype(str).unique()):
        ids = known.loc[known["y16"].astype(str) == label, "case_id"].astype(str).to_numpy()
        rng.shuffle(ids)
        n_train, n_val, n_test = _counts(len(ids))
        buckets["train"].extend(ids[:n_train])
        buckets["val"].extend(ids[n_train:n_train + n_val])
        buckets["test"].extend(ids[n_train + n_val:n_train + n_val + n_test])
        counts[label] = {"train": n_train, "val": n_val, "test": n_test, "n": int(len(ids))}
    return {
        "seed": int(seed),
        "ratios": list(RATIOS),
        "label": "y16",
        "excluded": ["unknown"],
        "train": sorted(str(case_id) for case_id in buckets["train"]),
        "val": sorted(str(case_id) for case_id in buckets["val"]),
        "test": sorted(str(case_id) for case_id in buckets["test"]),
        "counts": counts,
    }


def describe(split: dict | None = None, frame=None, label_col: str = "y16") -> str:
    """One text table of the shared split.

    The split ids stay the y16 stratification. Pass ``frame`` and ``label_col``
    to count those same images under the training label.
    """
    split = split or get_split()
    if frame is None:
        counts = split.get("counts") or {}
        header = "diagnosis"
    else:
        from edit_encoder.edit.learn_y.data import label_column

        header = label_column(label_col)
        counts = _counts_by_label(split, frame, header)
    lines = [
        f"train {len(split['train'])}  val {len(split['val'])}  test {len(split['test'])}",
        f"{header:<36} {'train':>6} {'val':>6} {'test':>6}",
    ]
    for label in sorted(counts, key=lambda name: -counts[name]["n"]):
        row = counts[label]
        lines.append(f"{label:<36} {row['train']:6d} {row['val']:6d} {row['test']:6d}")
    return "\n".join(lines)


def _counts_by_label(split: dict, frame, label_col: str) -> dict:
    """How the shared split ids fall under ``label_col``."""
    if label_col not in frame.columns:
        raise KeyError(f"{label_col} is not a column on the case table")
    work = frame.drop_duplicates("case_id").copy()
    work["case_id"] = work["case_id"].astype(str)
    counts = {}
    for part in ("train", "val", "test"):
        labels = work.loc[work["case_id"].isin(set(split[part])), label_col].astype(str)
        for label, n in labels.value_counts().items():
            row = counts.setdefault(str(label), {"train": 0, "val": 0, "test": 0, "n": 0})
            row[part] = int(n)
            row["n"] += int(n)
    return counts


def _counts(n: int) -> tuple[int, int, int]:
    """Return ``(train, val, test)`` as close to 60/20/20 as the count allows."""
    if n <= 0:
        return (0, 0, 0)
    if n == 1:
        return (1, 0, 0)
    if n == 2:
        return (1, 0, 1)
    raw = np.array(RATIOS) * n
    counts = np.floor(raw).astype(int)
    counts = np.maximum(counts, 1)
    remainder = np.argsort(-(raw - np.floor(raw)))
    while int(counts.sum()) < n:
        for index in remainder:
            if int(counts.sum()) >= n:
                break
            counts[index] += 1
    while int(counts.sum()) > n:
        surplus = counts - raw
        index = max((i for i in range(3) if counts[i] > 1), key=lambda i: float(surplus[i]))
        counts[index] -= 1
    return tuple(int(value) for value in counts)


def _path(seed: int) -> Path:
    return SPLIT_DIR / f"dscope_y16_seed{int(seed)}.json"


def _cases():
    from utils.cases import cases

    return cases("dscope")
