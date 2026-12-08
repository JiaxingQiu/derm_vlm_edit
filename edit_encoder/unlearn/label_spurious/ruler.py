"""Ruler score from periodic tick marks along the inner border of the field."""

from __future__ import annotations

import numpy as np
import pandas as pd
from tqdm import tqdm

from edit_encoder.unlearn.label_spurious.io import load_cases, load_rgb

SCORE = "ruler_score"


def score_image(rgb: np.ndarray) -> float:
    """Strongest tick-frequency peak along the four inner edges."""
    gray = rgb.astype(np.float32).mean(axis=2)
    height, width = gray.shape
    short = min(height, width)
    band = max(6, int(0.06 * short))
    inset = max(2, int(0.02 * short))
    strips = (
        gray[inset:inset + band, :],
        gray[height - inset - band:height - inset, :],
        gray[:, inset:inset + band],
        gray[:, width - inset - band:width - inset],
    )
    best = 0.0
    for strip in strips:
        if strip.ndim != 2 or min(strip.shape) < 4:
            continue
        profile = strip.mean(axis=0 if strip.shape[1] >= strip.shape[0] else 1)
        profile = profile - profile.mean()
        if float(profile.std()) < 1.0:
            continue
        spectrum = np.abs(np.fft.rfft(profile))
        freqs = np.fft.rfftfreq(profile.size)
        keep = (freqs > 1.0 / 36.0) & (freqs < 1.0 / 6.0)
        if not np.any(keep):
            continue
        peak = float(spectrum[keep].max() / (spectrum[1:].mean() + 1e-6))
        best = max(best, peak)
    return best


def scores(frame: pd.DataFrame | None = None, max_side: int = 512) -> pd.DataFrame:
    frame = load_cases() if frame is None else frame
    values = []
    for row in tqdm(frame.itertuples(index=False), total=len(frame), desc="ruler"):
        values.append(score_image(load_rgb(row.path, max_side)))
    return pd.DataFrame({"case_id": frame["case_id"].astype(str), SCORE: values})
