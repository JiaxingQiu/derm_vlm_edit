"""Dermoscope border: a dark ring at the edge of the circular field.

The ring is compared with the skin inside it. Pixels outside the circle, and
pixels that are already pure black, are left out so this score is not the
black-background score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from tqdm import tqdm

from edit_encoder.unlearn.label_spurious.io import load_cases, load_rgb

SCORE = "dermoscope_border_score"


def score_image(rgb: np.ndarray) -> float:
    """How much darker the field rim is than the skin inside it."""
    luminance = rgb.mean(axis=2)
    height, width = luminance.shape
    yy, xx = np.ogrid[:height, :width]
    cy, cx = (height - 1) / 2.0, (width - 1) / 2.0
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    short = min(height, width)
    visible = luminance > 15
    rim = (dist >= 0.38 * short) & (dist <= 0.46 * short) & visible
    inner = (dist >= 0.12 * short) & (dist <= 0.28 * short) & visible
    if int(rim.sum()) < 30 or int(inner.sum()) < 30:
        return 0.0
    inner_mean = float(luminance[inner].mean())
    rim_mean = float(luminance[rim].mean())
    return (inner_mean - rim_mean) / (inner_mean + 1e-6)


def scores(frame: pd.DataFrame | None = None, max_side: int = 384) -> pd.DataFrame:
    frame = load_cases() if frame is None else frame
    values = []
    for row in tqdm(frame.itertuples(index=False), total=len(frame), desc="dermoscope_border"):
        values.append(score_image(load_rgb(row.path, max_side)))
    return pd.DataFrame({"case_id": frame["case_id"].astype(str), SCORE: values})
