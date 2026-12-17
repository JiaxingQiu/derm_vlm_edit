"""What an unlearn editor is allowed to read.

Image paths and the spurious-label matrix. Diagnosis labels are not loaded
here; kNN scoring reads them later, only to measure retrieval.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_VIZ = _REPO / "run" / "viz_encoder"
if str(_VIZ) not in sys.path:
    sys.path.insert(0, str(_VIZ))

LABELS = (
    Path(__file__).resolve().parent
    / "label_spurious"
    / "ai_labels"
    / "spurious_labels_gpt54.csv"
)


def images():
    """Dermoscopy table with ``case_id`` and ``path``."""
    from utils.cases import cases

    frame = cases("dscope")
    return frame.loc[:, ["case_id", "path"]].copy()


def spurious_labels(path: str | Path | None = None) -> pd.DataFrame:
    """Spurious label matrix indexed by ``case_id``.

    Score columns (``*_score``) are left out so an artifact is not entered
    twice, once as a score and once as a label. The file is the merged table
    from ``label_spurious/``.
    """
    source = Path(path) if path else LABELS
    if not source.is_file():
        raise FileNotFoundError(
            f"No spurious label table at {source}. "
            "Finish label_spurious and write ai_labels/spurious_labels_*.csv."
        )
    frame = pd.read_csv(source)
    if "case_id" not in frame.columns:
        raise ValueError(f"{source} has no case_id column")
    frame["case_id"] = frame["case_id"].astype(str)
    labels = frame.set_index("case_id")
    columns = [column for column in labels.columns if not str(column).endswith("_score")]
    if not columns:
        raise ValueError(f"{source} has no spurious label columns")
    labels = labels.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    labels = labels.dropna(axis=1, how="all")
    labels = labels.dropna(axis=0, how="any")
    print(f"[unlearn] {len(labels)} images, {labels.shape[1]} spurious labels from {source.name}")
    return labels
