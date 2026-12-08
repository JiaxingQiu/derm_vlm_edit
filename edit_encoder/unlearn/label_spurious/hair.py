"""Dark hair coverage.

A morphological black-hat keeps thin dark structures and ignores the interior
of a large dark lesion. The score is the fraction of those pixels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import binary_opening, grey_closing
from tqdm import tqdm

from edit_encoder.unlearn.label_spurious.io import load_cases, load_rgb

SCORE = "hair_score"


def score_image(rgb: np.ndarray) -> float:
    gray = rgb.mean(axis=2)
    blackhat = grey_closing(gray, size=(11, 11)) - gray
    hair = (blackhat > 18) & (gray < 110)
    hair = binary_opening(hair, structure=np.ones((2, 2)))
    return float(hair.mean())


def scores(frame: pd.DataFrame | None = None, max_side: int = 768) -> pd.DataFrame:
    frame = load_cases() if frame is None else frame
    values = []
    for row in tqdm(frame.itertuples(index=False), total=len(frame), desc="hair"):
        values.append(score_image(load_rgb(row.path, max_side)))
    return pd.DataFrame({"case_id": frame["case_id"].astype(str), SCORE: values})
