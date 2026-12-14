"""YOLO26s-seg lesion detector — returns a box directly.

The model is ``christiankhoury05/lesion-segmentation-model-1`` on HuggingFace,
a YOLO26s-seg fine-tuned on ISIC 2018 Task 1 (Dice 0.887, 11.4M params).
It outputs both a bounding box and a segmentation mask per detection.
We use the **bounding box** directly (no mask-to-box conversion needed).

The box is rescaled onto the 512 thumbnail coordinate system so the rest
of the pipeline (square-crop → encode) works unchanged.

Requires: ``pip install ultralytics``
Weights:  ``christiankhoury05/lesion-segmentation-model-1`` (23 MB, auto-download)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

_REPO = Path(__file__).resolve().parents[6]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from edit_encoder.edit.unlearn.editors.image_editors._crop import draw_box, open_thumbnail

HUB = "christiankhoury05/lesion-segmentation-model-1"
WEIGHT_FILE = "best.pt"
CONF = 0.25

_MODEL = None


def detect_frame(
    frame: pd.DataFrame,
    *,
    max_images: int = 0,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Box the requested rows.  No CSV cache — YOLO is fast enough."""
    frame = frame.copy()
    frame["case_id"] = frame["case_id"].astype(str)
    if "path" not in frame.columns:
        raise ValueError("frame must include case_id and path")
    targets = list(dict.fromkeys(frame["case_id"].tolist()))
    if max_images > 0:
        targets = targets[: int(max_images)]
    paths = frame.drop_duplicates("case_id").set_index("case_id")["path"]

    model = _load()
    rows: list[dict] = []
    for case_id in targets:
        path = paths.get(case_id)
        if path is None or not Path(str(path)).is_file():
            raise FileNotFoundError(f"No image for {case_id}: {path}")
        thumb = open_thumbnail(path)
        tw, th = thumb.size
        box, raw = _detect_one(model, path, tw, th)
        rows.append(_row(case_id, box, (tw, th), raw))
        thumb.close()
    print(f"[yolo_lesion] {len(rows)} images boxed")
    return pd.DataFrame(rows)


def boxed_thumbnail(path: str | Path, x: int, y: int, w: int, h: int, ok: int = 1) -> Image.Image:
    thumb = open_thumbnail(path)
    if int(ok) == 1:
        return draw_box(thumb, int(x), int(y), int(w), int(h))
    return thumb


def _detect_one(model, path: str, tw: int, th: int) -> tuple[tuple | None, str]:
    """Run YOLO on the full-res image, rescale the best box onto the thumbnail."""
    results = model.predict(str(path), conf=CONF, verbose=False, imgsz=640)
    r = results[0]
    if r.boxes is None or len(r.boxes) == 0:
        return None, "yolo_lesion no_detection"

    # pick highest-confidence detection
    idx = int(r.boxes.conf.argmax())
    x1, y1, x2, y2 = r.boxes.xyxy[idx].tolist()
    conf = float(r.boxes.conf[idx])
    orig_h, orig_w = r.orig_img.shape[:2]

    # rescale to thumbnail coordinates
    sx = tw / float(orig_w)
    sy = th / float(orig_h)
    bx = int(round(x1 * sx))
    by = int(round(y1 * sy))
    bw = int(round((x2 - x1) * sx))
    bh = int(round((y2 - y1) * sy))

    # clamp
    bx = max(0, min(bx, tw - 1))
    by = max(0, min(by, th - 1))
    bw = max(1, min(bw, tw - bx))
    bh = max(1, min(bh, th - by))

    raw = f"yolo_lesion conf={conf:.3f} orig=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})"
    return (bx, by, bw, bh), raw


def _load():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    from huggingface_hub import hf_hub_download
    from ultralytics import YOLO

    weight_path = hf_hub_download(HUB, WEIGHT_FILE)
    _MODEL = YOLO(weight_path)
    print(f"[yolo_lesion] loaded {HUB}")
    return _MODEL


def _row(case_id: str, box, size: tuple[int, int], raw: str) -> dict:
    ok = box is not None
    return {
        "case_id": case_id,
        "x": 0 if not ok else int(box[0]),
        "y": 0 if not ok else int(box[1]),
        "w": 0 if not ok else int(box[2]),
        "h": 0 if not ok else int(box[3]),
        "thumb_w": int(size[0]),
        "thumb_h": int(size[1]),
        "ok": int(ok),
        "raw": " ".join(str(raw).split()),
    }
