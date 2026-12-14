"""Black background: near-black pixels outside the circular field.

This is the square black padding around the dermoscopy circle. It is separate
from the dermoscope's own ring, which is scored in ``dermoscope_border.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from tqdm import tqdm

from edit_encoder.edit.unlearn.label_spurious.io import load_cases, load_rgb

SCORE = "black_background_score"


def score_image(rgb: np.ndarray) -> float:
    """Fraction of near-black pixels outside the inscribed circular field."""
    luminance = rgb.mean(axis=2)
    height, width = luminance.shape
    yy, xx = np.ogrid[:height, :width]
    cy, cx = (height - 1) / 2.0, (width - 1) / 2.0
    radius = 0.46 * min(height, width)
    outside = (yy - cy) ** 2 + (xx - cx) ** 2 > radius ** 2
    if not np.any(outside):
        return 0.0
    return float((luminance[outside] < 25).mean())


def scores(frame: pd.DataFrame | None = None, max_side: int = 384) -> pd.DataFrame:
    frame = load_cases() if frame is None else frame
    values = []
    for row in tqdm(frame.itertuples(index=False), total=len(frame), desc="black_background"):
        values.append(score_image(load_rgb(row.path, max_side)))
    return pd.DataFrame({"case_id": frame["case_id"].astype(str), SCORE: values})
