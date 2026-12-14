"""Intra-individual human-feedback edit sets.

Thin wrapper: annotation loading and split logic live in ``human/shared/``.
This module only re-exports them so callers have a local entry point.
"""

from __future__ import annotations

import sys
from pathlib import Path

_INTRA = Path(__file__).resolve().parent
_HUMAN_SHARED = _INTRA.parent / "shared"
if str(_HUMAN_SHARED) not in sys.path:
    sys.path.insert(0, str(_HUMAN_SHARED))

from annotations import load_annotations  # noqa: F401
from splits import split_longitudinal, split_stratified  # noqa: F401

__all__ = [
    "load_annotations",
    "split_longitudinal",
    "split_stratified",
]
