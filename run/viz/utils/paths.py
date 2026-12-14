"""Repo paths shared by the embedding viz."""

from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CACHE = REPO / "run" / "viz" / ".cache"
OUT = REPO / "run" / "viz" / "out"
