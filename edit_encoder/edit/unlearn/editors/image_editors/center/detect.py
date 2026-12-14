"""Fixed center-quarter crop.  No model, no detection.

The box is the center 1/4 area of the 512 thumbnail
(half-width × half-height, centered).  Every image gets the same
relative crop, so this is a pure baseline for the image-engineering
ablation: does *any* crop improve retrieval, even a dumb one?
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from PIL import Image

_REPO = Path(__file__).resolve().parents[6]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from edit_encoder.edit.unlearn.editors.image_editors._crop import draw_box, open_thumbnail


def detect_frame(
    frame: pd.DataFrame,
    *,
    max_images: int = 0,
) -> pd.DataFrame:
    """Return center-quarter boxes.  No caching needed."""
    frame = frame.copy()
    frame["case_id"] = frame["case_id"].astype(str)
    if "path" not in frame.columns:
        raise ValueError("frame must include case_id and path")
    targets = list(dict.fromkeys(frame["case_id"].tolist()))
    if max_images > 0:
        targets = targets[: int(max_images)]
    paths = frame.drop_duplicates("case_id").set_index("case_id")["path"]
    rows = []
    for case_id in targets:
        path = paths.get(case_id)
        if path is None or not Path(str(path)).is_file():
            raise FileNotFoundError(f"No image for {case_id}: {path}")
        thumb = open_thumbnail(path)
        w, h = thumb.size
        thumb.close()
        bx = w // 4
        by = h // 4
        bw = w // 2
        bh = h // 2
        rows.append({
            "case_id": case_id,
            "x": bx,
            "y": by,
            "w": bw,
            "h": bh,
            "thumb_w": w,
            "thumb_h": h,
            "ok": 1,
            "raw": f"center_quarter {bx},{by},{bw},{bh}",
        })
    print(f"[center] {len(rows)} images boxed (center 1/4 area)")
    return pd.DataFrame(rows)


def boxed_thumbnail(path: str | Path, x: int, y: int, w: int, h: int, ok: int = 1) -> Image.Image:
    thumb = open_thumbnail(path)
    if int(ok) == 1:
        return draw_box(thumb, int(x), int(y), int(w), int(h))
    return thumb
