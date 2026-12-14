"""Hair density: DullRazor-style morphological hair detection (Lee, Comp Bio Med 1997).

Morphological closing minus original isolates dark thin structures (hairs).
The score is the fraction of field-of-view pixels classified as hair.
Dense hair ≫ sparse background strands, so a threshold separates them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from tqdm import tqdm

from edit_encoder.edit.unlearn.label_spurious.io import load_cases, load_rgb

SCORE = "hair_density"


def score_image(rgb: np.ndarray) -> float:
    """Fraction of FOV pixels that are hair-like (DullRazor morphological filter)."""
    from scipy.ndimage import grey_closing

    gray = rgb.astype(np.float32).mean(axis=2)
    h, w = gray.shape

    # Mask: field of view (exclude black border outside inscribed circle)
    yy, xx = np.ogrid[:h, :w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    radius = 0.46 * min(h, w)
    fov = ((yy - cy) ** 2 + (xx - cx) ** 2) <= radius ** 2
    fov_pixels = int(fov.sum())
    if fov_pixels < 100:
        return 0.0

    # DullRazor: closing with a large kernel removes thin dark structures,
    # then (closed - original) highlights them.
    # Use multiple oriented line kernels to catch hairs at any angle.
    hair_map = np.zeros_like(gray, dtype=bool)
    for length in (15, 25):
        closed = grey_closing(gray, size=(1, length))  # horizontal
        diff_h = closed - gray
        closed = grey_closing(gray, size=(length, 1))  # vertical
        diff_v = closed - gray
        # Diagonal kernels via max of rotated rectangles
        closed = grey_closing(gray, size=(length, length))
        diff_d = closed - gray
        diff = np.maximum(np.maximum(diff_h, diff_v), diff_d)
        # Threshold: pixels where hair removal changes intensity significantly
        hair_map |= (diff > 18) & (gray < 160)

    # Only count within field of view
    return float(hair_map[fov].sum()) / fov_pixels


def scores(frame: pd.DataFrame | None = None, max_side: int = 512) -> pd.DataFrame:
    frame = load_cases() if frame is None else frame
    values = []
    for row in tqdm(frame.itertuples(index=False), total=len(frame), desc="hair"):
        values.append(score_image(load_rgb(row.path, max_side)))
    return pd.DataFrame({"case_id": frame["case_id"].astype(str), SCORE: values})
