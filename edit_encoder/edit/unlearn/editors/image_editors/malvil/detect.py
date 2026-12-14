"""MaLViL (MICCAI 2026) lesion segmentation → box.

MaLViL is a Vision-LSTM decoder on a PVTv2-B2 encoder, trained on
ISIC 2018 Task 1 (Dice 0.911, 143 MB).  It takes a 224×224 RGB image
normalised to [0, 1] and returns a binary lesion mask.  We resize the
mask back to the thumbnail and extract ``bbox_from_mask``.

Weights: ``afshinbigboy/MaLViL`` on HuggingFace (auto-download).
Code:    ``xmindflow/MaLViL`` on GitHub (cached torch.hub repo).

Requires: ``pip install timm einops scipy``
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

_REPO = Path(__file__).resolve().parents[6]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from edit_encoder.edit.unlearn.editors.image_editors._crop import bbox_from_mask, draw_box, open_thumbnail

IMG_SIZE = 224
_MODEL = None


def detect_frame(
    frame: pd.DataFrame,
    *,
    max_images: int = 0,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Box every image with MaLViL.  No CSV cache — fast enough on GPU."""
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
        box, raw = _detect_one(model, thumb)
        rows.append(_row(case_id, box, (tw, th), raw))
        thumb.close()
    print(f"[malvil] {len(rows)} images boxed")
    return pd.DataFrame(rows)


def boxed_thumbnail(path: str | Path, x: int, y: int, w: int, h: int, ok: int = 1) -> Image.Image:
    thumb = open_thumbnail(path)
    if int(ok) == 1:
        return draw_box(thumb, int(x), int(y), int(w), int(h))
    return thumb


def _detect_one(model, thumb: Image.Image) -> tuple[tuple | None, str]:
    """Run MaLViL on the thumbnail, return (x, y, w, h) or None."""
    import torch
    import torch.nn.functional as F

    tw, th = thumb.size
    rgb = np.asarray(thumb, dtype=np.float32)
    if rgb.ndim == 2:
        rgb = np.stack([rgb] * 3, axis=-1)
    else:
        rgb = rgb[..., :3]

    x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)  # (1,3,H,W)
    x = F.interpolate(x, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False, antialias=True)
    x = (x - x.min()) / (x.max() - x.min() + 1e-8)

    dev = next(model.parameters()).device
    with torch.no_grad():
        logits, _ = model(x.to(dev))
        pred = logits[0].argmax(dim=1).cpu()  # (1, 224, 224)

    mask_up = F.interpolate(pred.float().unsqueeze(0), size=(th, tw), mode="nearest")
    mask = mask_up[0, 0].numpy().astype(np.uint8)

    n_pos = int(mask.sum())
    frac = n_pos / mask.size
    box = bbox_from_mask(mask)
    raw = f"malvil pixels={n_pos} frac={frac:.3f}"
    if box is not None:
        raw += f" box={box[0]},{box[1]},{box[2]},{box[3]}"
    return box, raw


def _load():
    """Load MaLViL by importing the cached hubconf directly (avoids torch.hub.load hanging)."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL

    import torch

    hub_repo = _find_repo()
    hubconf_path = os.path.join(hub_repo, "hubconf.py")
    spec = importlib.util.spec_from_file_location("_malvil_hubconf", hubconf_path)
    hubconf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hubconf)

    net = hubconf.malvil(dataset="isic2018", pretrained=True, map_location="cpu")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net.to(dev).eval()
    _MODEL = net
    print(f"[malvil] loaded afshinbigboy/MaLViL (isic2018) on {dev}")
    return _MODEL


def _find_repo() -> str:
    """Locate the cached xmindflow/MaLViL torch.hub repo on disk."""
    candidates = []
    for base in (
        os.path.join(os.environ.get("TORCH_HOME", os.path.join(str(Path.home()), ".cache", "torch")), "hub"),
        "/scratch/jq2uw/hf_cache/torch/hub",
    ):
        for name in ("xmindflow_MaLViL_main", "xmindflow_MaLViL_master"):
            candidates.append(os.path.join(base, name))

    for path in candidates:
        if os.path.isdir(path) and os.path.isfile(os.path.join(path, "hubconf.py")):
            return path
    raise FileNotFoundError(
        f"Cannot find xmindflow/MaLViL torch.hub cache. Looked in: {candidates}"
    )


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
