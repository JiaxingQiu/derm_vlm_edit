"""Repo paths shared by the embedding viz."""

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CACHE = REPO / "viz" / ".cache"
OUT = REPO / "viz" / "out"
