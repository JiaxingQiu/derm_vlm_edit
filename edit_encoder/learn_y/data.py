"""What a learn_y editor is allowed to read: images and y16 diagnosis labels."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_VIZ = _REPO / "viz"
if str(_VIZ) not in sys.path:
    sys.path.insert(0, str(_VIZ))


def filter_labels(frame, top_k: int | None = None):
    """Keep known diagnoses, optionally the ``top_k`` most common ones.

    Returns ``(filtered_frame, kept_labels_sorted)``.
    """
    known = frame["y16"].astype(str).str.lower() != "unknown"
    frame = frame.loc[known].reset_index(drop=True)
    if top_k is not None:
        counts = frame["y16"].value_counts()
        keep = set(counts.index[:top_k])
        frame = frame.loc[frame["y16"].isin(keep)].reset_index(drop=True)
    labels = sorted(frame["y16"].astype(str).unique())
    return frame, labels


def load(top_k: int | None = None):
    """``(frame, diagnosis names)`` for diagnosis-supervised editors."""
    from utils.cases import cases

    return filter_labels(cases("dscope"), top_k=top_k)
