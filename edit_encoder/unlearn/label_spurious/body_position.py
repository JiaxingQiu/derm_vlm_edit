"""Body position, copied from the MIDAS anatomical site of each lesion."""

from __future__ import annotations

import pandas as pd

from edit_encoder.unlearn.label_spurious.io import load_cases


def scores(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    frame = load_cases() if frame is None else frame
    out = frame[["case_id", "x_location"]].copy()
    out["case_id"] = out["case_id"].astype(str)
    return out.rename(columns={"x_location": "body_position"})
