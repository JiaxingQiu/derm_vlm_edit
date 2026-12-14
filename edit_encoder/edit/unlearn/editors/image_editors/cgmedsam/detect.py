"""CG-MedSAM lesion box on the 512 thumbnail.

Pipeline:
  1. ``auto_detect_prompt_bbox`` (OpenCV Otsu + contour) → initial (x1,y1,x2,y2).
  2. CG-MedSAM forward pass with CG-Adapter → binary mask.
  3. ``bbox_from_mask`` → refined (x, y, w, h) on the thumbnail.

If the CG-MedSAM model cannot be loaded (missing weights / package), the
editor falls back to the OpenCV auto-box from step 1 alone and sets
``raw`` to ``"opencv_only …"``.

Local setup (files are NOT tracked by git — download once)::

    # 1. Clone the vendor repo into .cache/
    git clone https://github.com/raju-sah/MedSAM-For-Skin-Segmentation.git \\
        edit_encoder/unlearn/editors/image_editors/.cache/cgmedsam/vendor

    # 2. Download weights from HuggingFace into .cache/
    #    (or let the code auto-download via huggingface_hub)
    huggingface-cli download raju-ai/CG-MedSAM medsam_vit_b.pth \\
        --local-dir edit_encoder/unlearn/editors/image_editors/.cache/cgmedsam
    huggingface-cli download raju-ai/CG-MedSAM best_cg_adapter_model.pth \\
        --local-dir edit_encoder/unlearn/editors/image_editors/.cache/cgmedsam

Official source:
  https://github.com/raju-sah/MedSAM-For-Skin-Segmentation
Weights:
  https://huggingface.co/raju-ai/CG-MedSAM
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

from edit_encoder.edit.unlearn.editors.image_editors._crop import bbox_from_mask, draw_box, open_thumbnail

_EDITORS = Path(__file__).resolve().parents[1]
_LOCAL = _EDITORS / ".cache" / "cgmedsam"
VENDOR = _LOCAL / "vendor"
BASE_WEIGHT = _LOCAL / "medsam_vit_b.pth"
ADAPTER_WEIGHT = _LOCAL / "best_cg_adapter_model.pth"
CACHE = _LOCAL / "boxes.csv"
SOURCE_URL = "https://github.com/raju-sah/MedSAM-For-Skin-Segmentation"
HF_REPO = "raju-ai/CG-MedSAM"

_MODEL = None
_DEVICE = None


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def detect_frame(
    frame: pd.DataFrame,
    *,
    max_images: int = 0,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Box the requested rows.  Ids already in ``tmp/boxes.csv`` are skipped."""
    frame = frame.copy()
    frame["case_id"] = frame["case_id"].astype(str)
    if "path" not in frame.columns:
        raise ValueError("frame must include case_id and path")
    paths = frame.drop_duplicates("case_id").set_index("case_id")["path"]
    targets = list(dict.fromkeys(frame["case_id"].tolist()))
    if max_images > 0:
        targets = targets[: int(max_images)]
    pending = targets if overwrite else [cid for cid in targets if cid not in _done()]
    print(f"[cgmedsam] {len(pending)} images to box, {len(targets) - len(pending)} already cached")
    if pending:
        model, device, using_model = _ensure_model()
        batch: list[dict] = []
        for case_id in pending:
            path = paths.get(case_id)
            if path is None or not Path(str(path)).is_file():
                raise FileNotFoundError(f"No dermoscopy image for {case_id}: {path}")
            thumb = open_thumbnail(path)
            box, raw = _box_thumbnail(thumb, model, device, using_model)
            batch.append(_row(case_id, box, thumb.size, raw))
            thumb.close()
            if len(batch) >= 10:
                _append(batch)
                batch = []
        if batch:
            _append(batch)
    return _cached_rows(targets)


def boxed_thumbnail(path: str | Path, x: int, y: int, w: int, h: int, ok: int) -> Image.Image:
    thumb = open_thumbnail(path)
    if int(ok) == 1:
        return draw_box(thumb, int(x), int(y), int(w), int(h))
    return thumb


# ---------------------------------------------------------------------------
# detection
# ---------------------------------------------------------------------------

def _box_thumbnail(
    thumb: Image.Image,
    model,
    device,
    using_model: bool,
) -> tuple[tuple[int, int, int, int] | None, str]:
    """Auto-box → (optionally) CG-MedSAM mask → bbox_from_mask."""
    import cv2

    rgb = np.asarray(thumb, dtype=np.uint8)

    # Step 1 — OpenCV auto prompt box (x1, y1, x2, y2)
    auto_bbox = _auto_detect_prompt_bbox(rgb)

    if not using_model or model is None:
        x1, y1, x2, y2 = auto_bbox
        w, h = x2 - x1, y2 - y1
        if w < 2 or h < 2:
            return None, "opencv_only box_too_small"
        return (x1, y1, w, h), f"opencv_only bbox={x1},{y1},{x2},{y2}"

    # Step 2 — CG-MedSAM mask
    mask = _medsam_mask(model, rgb, auto_bbox, device)
    box = bbox_from_mask(mask)
    raw = f"cgmedsam prompt_bbox={auto_bbox}"
    if box is None:
        # fall back to the OpenCV box
        x1, y1, x2, y2 = auto_bbox
        w, h = x2 - x1, y2 - y1
        if w < 2 or h < 2:
            return None, raw + " mask_empty fallback_too_small"
        return (x1, y1, w, h), raw + " mask_empty fallback_opencv"
    return box, raw + f" mask_box={box}"


def _medsam_mask(model, rgb: np.ndarray, bbox: tuple, device) -> np.ndarray:
    """Run CG-MedSAM forward pass, return binary mask at thumbnail resolution."""
    import torch
    import torch.nn.functional as F

    _add_vendor()
    from src.eval.inference_utils import compute_lab_contrast_proxy

    orig_h, orig_w = rgb.shape[:2]
    target_size = 1024

    contrast_info = compute_lab_contrast_proxy(rgb, bbox)
    import cv2
    resized = cv2.resize(rgb, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    img_tensor = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    img_tensor = ((img_tensor - 0.5) / 0.5).to(device)

    scale_x = target_size / float(orig_w)
    scale_y = target_size / float(orig_h)
    x1, y1, x2, y2 = bbox
    scaled_box = torch.tensor(
        [[x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y]],
        dtype=torch.float32, device=device,
    )
    c_tensor = torch.tensor(
        [[contrast_info["c_normalized"]]], dtype=torch.float32, device=device,
    )

    with torch.no_grad():
        if hasattr(model, "mode") and model.mode == "cg_adapter":
            logits = model(img_tensor, scaled_box, c_prompt=c_tensor)
        else:
            logits = model(img_tensor, scaled_box)
        upsampled = F.interpolate(logits, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        probs = torch.sigmoid(upsampled).squeeze().cpu().numpy()

    return (probs >= 0.5).astype(np.uint8)


def _auto_detect_prompt_bbox(rgb: np.ndarray) -> tuple[int, int, int, int]:
    """OpenCV Otsu + contour → (x1, y1, x2, y2).  Copied from CG-MedSAM repo."""
    import cv2

    orig_h, orig_w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (11, 11), 0)
    inv = cv2.bitwise_not(blurred)
    _, thresh = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        center_x, center_y = orig_w / 2.0, orig_h / 2.0
        best_cnt, best_score = None, -1.0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 200:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            dist = np.sqrt(((x + w / 2.0) - center_x) ** 2 + ((y + h / 2.0) - center_y) ** 2)
            score = area / (1.0 + 0.005 * dist)
            if score > best_score:
                best_score = score
                best_cnt = cnt
        if best_cnt is not None:
            x, y, w, h = cv2.boundingRect(best_cnt)
            pad_x = int(round(0.12 * w))
            pad_y = int(round(0.12 * h))
            return (
                max(0, x - pad_x),
                max(0, y - pad_y),
                min(orig_w, x + w + pad_x),
                min(orig_h, y + h + pad_y),
            )

    # fallback: center 60%
    return (
        int(round(0.20 * orig_w)),
        int(round(0.20 * orig_h)),
        int(round(0.80 * orig_w)),
        int(round(0.80 * orig_h)),
    )


# ---------------------------------------------------------------------------
# model loading
# ---------------------------------------------------------------------------

def _ensure_model():
    """Load CG-MedSAM once.  Returns ``(model, device, True)`` or ``(None, None, False)``."""
    global _MODEL, _DEVICE
    if _MODEL is not None:
        return _MODEL, _DEVICE, True

    try:
        import torch
        _add_vendor()
        from src.eval.inference_utils import load_model, _ensure_segment_anything_compatibility
        _ensure_segment_anything_compatibility()

        base_path = _resolve_weight(BASE_WEIGHT, "medsam_vit_b.pth")
        adapter_path = _resolve_weight(ADAPTER_WEIGHT, "best_cg_adapter_model.pth")
        if base_path is None or adapter_path is None:
            print("[cgmedsam] weights not found — falling back to OpenCV-only boxing")
            return None, None, False

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, is_mock = load_model(
            model_name="cg_adapter",
            checkpoint_path=str(adapter_path),
            base_checkpoint_path=str(base_path),
            device=device,
        )
        _MODEL = model
        _DEVICE = device
        tag = "mock" if is_mock else "real"
        print(f"[cgmedsam] loaded CG-MedSAM ({tag}) on {device}")
        return model, device, True

    except Exception as exc:
        print(f"[cgmedsam] cannot load model ({exc}) — falling back to OpenCV-only boxing")
        return None, None, False


def _resolve_weight(local: Path, name: str) -> Path | None:
    if local.is_file():
        return local
    # try HF cache
    try:
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(HF_REPO, name))
    except Exception:
        return None


def _add_vendor():
    vendor = str(VENDOR)
    if vendor not in sys.path:
        sys.path.insert(0, vendor)


# ---------------------------------------------------------------------------
# CSV cache (same pattern as sam / skinsam / vlm_crop)
# ---------------------------------------------------------------------------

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


def _done() -> set[str]:
    if not CACHE.is_file():
        return set()
    table = pd.read_csv(CACHE)
    if "case_id" not in table.columns:
        return set()
    return set(table["case_id"].astype(str))


def _append(batch: list[dict]) -> None:
    _LOCAL.mkdir(parents=True, exist_ok=True)
    fresh = pd.DataFrame(batch)
    fresh["case_id"] = fresh["case_id"].astype(str)
    if CACHE.is_file():
        old = pd.read_csv(CACHE)
        old["case_id"] = old["case_id"].astype(str)
        old = old.loc[~old["case_id"].isin(set(fresh["case_id"]))]
        fresh = pd.concat([old, fresh], ignore_index=True)
    fresh.to_csv(CACHE, index=False)
    print(f"[cgmedsam] cached {len(batch)} → {CACHE.name}")


def _cached_rows(targets: list[str]) -> pd.DataFrame:
    columns = ["case_id", "x", "y", "w", "h", "thumb_w", "thumb_h", "ok", "raw"]
    if not CACHE.is_file():
        return pd.DataFrame(columns=columns)
    table = pd.read_csv(CACHE)
    table["case_id"] = table["case_id"].astype(str)
    table = table.drop_duplicates("case_id").set_index("case_id")
    missing = [cid for cid in targets if cid not in table.index]
    if missing:
        raise FileNotFoundError(f"detect() has no cached box for {missing[0]}")
    return table.loc[targets].reset_index()
