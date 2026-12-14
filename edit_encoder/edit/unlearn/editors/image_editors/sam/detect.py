"""Center-point SAM mask, then the minimal box on the 512 thumbnail.

``facebook/sam-vit-base`` is the original SAM ViT-B. ``ahishamm/skinsam`` is the
same architecture with the mask decoder fine-tuned on ISIC and PH2. Both load
through transformers. The prompt is the thumbnail center, because a dermoscopy
lesion is photographed in the middle of the field. The chosen mask is the
highest-scoring one that is not the whole frame and does not touch the border.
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

_CACHE_ROOT = Path(__file__).resolve().parent.parent / ".cache"
COLUMNS = ["case_id", "x", "y", "w", "h", "thumb_w", "thumb_h", "ok", "raw"]

_LOADED: dict[str, tuple] = {}


def detect_frame(
    frame: pd.DataFrame,
    *,
    hub: str,
    tag: str,
    max_images: int = 0,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Box the requested rows. Each ``tag`` keeps its own ``tmp/boxes.csv``."""
    if "case_id" not in frame.columns or "path" not in frame.columns:
        raise ValueError("frame must have case_id and path")
    cache = _cache(tag)
    work = frame.copy()
    work["case_id"] = work["case_id"].astype(str)
    targets = list(dict.fromkeys(work["case_id"].tolist()))
    if max_images > 0:
        targets = targets[: int(max_images)]
    done = set() if overwrite else _done(cache)
    pending = [case_id for case_id in targets if case_id not in done]
    print(f"[{tag}] {len(pending)} images to box, {len(targets) - len(pending)} already cached", flush=True)
    if pending:
        _box_pending(pending, work, hub=hub, tag=tag, cache=cache)
    if not cache.is_file():
        return pd.DataFrame(columns=COLUMNS)
    table = pd.read_csv(cache)
    table["case_id"] = table["case_id"].astype(str)
    return table.loc[table["case_id"].isin(targets)].drop_duplicates("case_id")


def boxed_thumbnail(path: str | Path, x: int, y: int, w: int, h: int, ok: int = 1) -> Image.Image:
    """Thumbnail with the detected box drawn when ``ok`` is 1."""
    thumb = open_thumbnail(path)
    if int(ok) == 1:
        return draw_box(thumb, int(x), int(y), int(w), int(h))
    return thumb


def _box_pending(pending: list[str], frame: pd.DataFrame, *, hub: str, tag: str, cache: Path) -> None:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor, model = _load(hub, device)
    paths = frame.drop_duplicates("case_id").set_index("case_id")["path"]
    batch = []
    for case_id in pending:
        path = paths.get(case_id)
        if path is None or not Path(str(path)).is_file():
            print(f"[{tag}] skip {case_id}: image missing", flush=True)
            batch.append(_row(case_id, None, (0, 0), "image missing"))
            continue
        thumb = open_thumbnail(path)
        size = thumb.size
        try:
            mask, raw = _center_mask(processor, model, thumb, device, hub)
            box = None if mask is None else bbox_from_mask(mask)
        finally:
            thumb.close()
        batch.append(_row(case_id, box, size, raw))
        print(f"[{tag}] {case_id} {raw}", flush=True)
        if len(batch) >= 10:
            _append(cache, tag, batch)
            batch = []
    if batch:
        _append(cache, tag, batch)


def _center_mask(processor, model, thumb: Image.Image, device: str, hub: str):
    import torch

    width, height = thumb.size
    point = [[width / 2.0, height / 2.0]]
    inputs = processor(images=thumb, input_points=[point], return_tensors="pt")
    moved = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
    with torch.no_grad():
        outputs = model(**moved)
    pred = outputs.pred_masks.detach().cpu()
    scores = outputs.iou_scores.detach().float().cpu()
    # pred is (batch, point_batch, num_masks, H, W). post_process indexes the
    # batch axis and interpolates a 4D (point_batch, num_masks, H, W) tensor.
    if pred.ndim == 4:
        pred = pred.unsqueeze(1)
    processed = processor.image_processor.post_process_masks(
        pred,
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu(),
    )[0]
    array = processed.detach().cpu().numpy()
    if array.ndim == 4:
        array = array.reshape(-1, array.shape[-2], array.shape[-1])
    if array.ndim == 2:
        array = array[None, ...]
    score = scores.numpy().reshape(-1)
    chosen, rank, iou = _choose(array.astype(bool), score)
    raw = f"{hub} center_point iou={iou:.3f} mask={rank}"
    return chosen, raw


def _choose(masks: np.ndarray, scores: np.ndarray):
    """Smallest focused mask for dermoscopy.

    SAM multi-mask output returns 3 hierarchical masks (small → large).
    For dermoscopy the largest is usually the circular field-of-view, not
    the lesion.  Selection tiers (first match wins):

      1. Any mask < 30 % of the frame with IoU > 0 → smallest by area.
      2. Any mask < 50 % of the frame, interior → smallest by area.
      3. Smallest mask by area (regardless of border / IoU).

    Masks that cover > 85 % of the frame are always discarded.
    Masks with fewer than 16 positive pixels are always discarded.
    """
    candidates = []
    for index in range(masks.shape[0]):
        mask = masks[index]
        area = int(mask.sum())
        if area < 16:
            continue
        fraction = area / float(mask.size)
        if fraction > 0.85:
            continue
        border = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
        iou = float(scores[index]) if index < len(scores) else 0.0
        candidates.append((area, fraction, border, iou, index, mask))
    if not candidates:
        return None, -1, 0.0
    # tier 1: small focused mask (< 30 % frame, any positive IoU)
    tier1 = [c for c in candidates if c[1] < 0.30 and c[3] > 0]
    if tier1:
        pick = min(tier1, key=lambda c: c[0])
        return pick[5], pick[4], pick[3]
    # tier 2: moderate mask (< 50 % frame, interior)
    tier2 = [c for c in candidates if c[1] < 0.50 and not c[2]]
    if tier2:
        pick = min(tier2, key=lambda c: c[0])
        return pick[5], pick[4], pick[3]
    # tier 3: anything that survived → pick smallest
    pick = min(candidates, key=lambda c: c[0])
    return pick[5], pick[4], pick[3]


def _load(hub: str, device: str):
    loaded = _LOADED.get(hub)
    if loaded is not None and loaded[2] == device:
        return loaded[0], loaded[1]
    from transformers import SamModel, SamProcessor

    processor = SamProcessor.from_pretrained(hub)
    model = SamModel.from_pretrained(hub).to(device).eval()
    _LOADED[hub] = (processor, model, device)
    return processor, model


def _cache(tag: str) -> Path:
    return _CACHE_ROOT / tag / "boxes.csv"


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


def _done(cache: Path) -> set[str]:
    if not cache.is_file():
        return set()
    table = pd.read_csv(cache)
    if "case_id" not in table.columns:
        return set()
    return set(table["case_id"].astype(str))


def _append(cache: Path, tag: str, batch: list[dict]) -> None:
    cache.parent.mkdir(parents=True, exist_ok=True)
    fresh = pd.DataFrame(batch)
    fresh["case_id"] = fresh["case_id"].astype(str)
    if cache.is_file():
        old = pd.read_csv(cache)
        old["case_id"] = old["case_id"].astype(str)
        old = old.loc[~old["case_id"].isin(set(fresh["case_id"]))]
        fresh = pd.concat([old, fresh], ignore_index=True)
    fresh.to_csv(cache, index=False)
    print(f"[{tag}] cached {len(batch)} → {cache.name}", flush=True)
