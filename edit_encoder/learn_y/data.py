"""What a learn_y editor is allowed to read: images and a diagnosis label.

``label_col`` is ``y16`` (default), ``y_mid`` (5-class morphology), or ``y3``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_VIZ = _REPO / "viz"
if str(_VIZ) not in sys.path:
    sys.path.insert(0, str(_VIZ))


LABEL_COLUMNS = ("y16", "y_mid", "y3")


def label_column(name: str | None) -> str:
    """Canonical supervision column. ``ymid`` is accepted as ``y_mid``."""
    key = "y16" if name is None else str(name).strip().lower().replace("-", "_")
    if key == "ymid":
        key = "y_mid"
    if key not in LABEL_COLUMNS:
        raise ValueError(f"label_col must be one of {LABEL_COLUMNS}, got {name!r}")
    return key


def filter_labels(frame, top_k: int | None = None, label_col: str = "y16"):
    """Keep known diagnoses, optionally the ``top_k`` most common ones.

    ``unknown`` is a missing label. The y_mid class ``Other`` and the y3 class
    ``other`` are real classes and are kept. Returns ``(filtered_frame, kept_labels_sorted)``.
    """
    label_col = label_column(label_col)
    if label_col not in frame.columns:
        raise KeyError(f"{label_col} is not a column on this frame")
    known = frame[label_col].astype(str).str.lower() != "unknown"
    frame = frame.loc[known].reset_index(drop=True)
    if top_k is not None:
        counts = frame[label_col].value_counts()
        keep = set(counts.index[:top_k])
        frame = frame.loc[frame[label_col].isin(keep)].reset_index(drop=True)
    labels = sorted(frame[label_col].astype(str).unique())
    return frame, labels


def load(top_k: int | None = None, label_col: str = "y16"):
    """``(frame, diagnosis names)`` for diagnosis-supervised editors."""
    from utils.cases import cases

    return filter_labels(cases("dscope"), top_k=top_k, label_col=label_col)
