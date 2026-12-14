"""Temperature: warm–cool score on the same axis as the unlearn temperature view.

Positive means more red than blue. The average is taken on a ring of skin
inside the circular field and outside the center, with the black border
removed, so the lesion and the dermoscope edge do not set the color.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from tqdm import tqdm

from edit_encoder.edit.unlearn.label_spurious.io import load_cases, load_rgb

SCORE = "warm_score"


def score_image(rgb: np.ndarray) -> float:
    """(mean R − mean B) / (mean R + mean B) on the surrounding-skin ring."""
    luminance = rgb.mean(axis=2)
    height, width = luminance.shape
    yy, xx = np.ogrid[:height, :width]
    cy, cx = (height - 1) / 2.0, (width - 1) / 2.0
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    short = min(height, width)
    ring = (dist >= 0.18 * short) & (dist <= 0.42 * short) & (luminance > 40)
    if int(ring.sum()) < 50:
        ring = luminance > 40
    pixels = rgb[ring].astype(np.float32)
    red = float(pixels[:, 0].mean())
    blue = float(pixels[:, 2].mean())
    return (red - blue) / (red + blue + 1e-6)


def scores(frame: pd.DataFrame | None = None, max_side: int = 384) -> pd.DataFrame:
    frame = load_cases() if frame is None else frame
    values = []
    for row in tqdm(frame.itertuples(index=False), total=len(frame), desc="temperature"):
        values.append(score_image(load_rgb(row.path, max_side)))
    return pd.DataFrame({"case_id": frame["case_id"].astype(str), SCORE: values})
