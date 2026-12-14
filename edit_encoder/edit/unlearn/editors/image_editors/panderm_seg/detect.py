"""Unsupervised lesion box from PanDerm patch energy.

This is patch energy, not a trained head, because concept masks are not in
the repo. There is no decoder and no use of diagnosis labels (``y16``).

PanDermEncoder.encode returns only the CLS token or the mean of the patches.
The frozen ViT-L/16 still exposes every token through ``forward_features``:
one CLS token plus a 14x14 grid of 1024-d patches, from a 224 input.

For one photograph the steps are:

1. Preprocess like ``PanDermEncoder._preprocess``: resize the short side to
   256, center-crop 224, ImageNet-normalize.
2. Run ``forward_features`` and drop the CLS token.
3. Score each patch by its L2 distance from the median patch vector.
4. Keep the high-energy patches. The black circular rim is also far from the
   median, so the kept region is the largest high-energy component that does
   not touch the 14x14 border. The threshold walks down from the top of the
   energy distribution and stops at the first interior blob of at least three
   patches, which is tighter than a single fixed cutoff.
5. Nearest-upsample that 14x14 map onto the thumbnail rectangle that
   corresponds to the 224 crop (the only pixels the ViT saw) and call
   ``bbox_from_mask``.

``raw`` is the literal string ``unsupervised_patch_energy``.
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

RAW = "unsupervised_patch_energy"
GRID = 14
CROP = 224
RESIZE_SHORT = 256
MIN_PATCHES = 3
COLUMNS = ["case_id", "x", "y", "w", "h", "thumb_w", "thumb_h", "ok", "raw"]

_LOCAL = Path(__file__).resolve().parents[1] / ".cache" / "panderm_seg"
CACHE = _LOCAL / "boxes.csv"


def detect_frame(
    frame: pd.DataFrame,
    *,
    max_images: int = 0,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Box the requested rows. Ids already in ``tmp/boxes.csv`` are not run again."""
    if "case_id" not in frame.columns or "path" not in frame.columns:
        raise ValueError("frame must have case_id and path")
    work = frame.copy()
    work["case_id"] = work["case_id"].astype(str)
    work = work.drop_duplicates("case_id", keep="first")
    targets = work["case_id"].tolist()
    if max_images > 0:
        targets = targets[: int(max_images)]
    done = set() if overwrite else _done()
    pending = [case_id for case_id in targets if case_id not in done]
    print(f"[panderm_seg] {len(pending)} images to box, {len(targets) - len(pending)} already cached", flush=True)
    if pending:
        paths = work.set_index("case_id")["path"]
        _box_pending(pending, paths)
    if not CACHE.is_file():
        return pd.DataFrame(columns=COLUMNS)
    table = pd.read_csv(CACHE)
    table["case_id"] = table["case_id"].astype(str)
    table = table.drop_duplicates("case_id", keep="last").set_index("case_id")
    missing = [case_id for case_id in targets if case_id not in table.index]
    if missing:
        raise FileNotFoundError(f"no cached box for {missing[0]}")
    table = table.loc[targets, COLUMNS[1:]].reset_index()
    for column in ("x", "y", "w", "h", "thumb_w", "thumb_h", "ok"):
        table[column] = table[column].astype(int)
    table["raw"] = RAW
    return table.loc[:, COLUMNS]


def boxed_thumbnail(path: str | Path, x: int, y: int, w: int, h: int) -> Image.Image:
    """Thumbnail with the detected rectangle drawn on it."""
    thumb = open_thumbnail(path)
    if int(w) <= 0 or int(h) <= 0:
        return thumb
    return draw_box(thumb, int(x), int(y), int(w), int(h))


def high_energy_mask(energy: np.ndarray) -> tuple[np.ndarray, int]:
    """Binary 14x14 mask of the high-energy lesion patches, and the percentile used.

    ``energy`` is the L2 distance of each patch from the median patch vector.
    Border-touching components are rejected because, on dermoscopy, that mode
    is the dark rim rather than the lesion. The search starts at the high tail
    so the box stays on the energetic core instead of growing into skin.
    """
    energy = np.asarray(energy, dtype=np.float32)
    if energy.shape != (GRID, GRID):
        raise ValueError(f"expected a {GRID}x{GRID} energy map, got {energy.shape}")
    best_small = None
    best_n = 0
    best_pct = 75
    for pct in range(96, 49, -2):
        interior = _interior(energy >= np.percentile(energy, pct))
        if not interior:
            continue
        largest = max(interior, key=lambda comp: int(comp.sum()))
        count = int(largest.sum())
        if count >= MIN_PATCHES:
            return largest, pct
        if count > best_n:
            best_small = largest
            best_n = count
            best_pct = pct
    if best_small is not None:
        return best_small, best_pct
    fallback = energy >= np.percentile(energy, 75)
    components = _components(fallback)
    if not components:
        return np.zeros_like(fallback, dtype=bool), 75
    return max(components, key=lambda comp: int(comp.sum())), 75


def _box_pending(pending: list[str], paths: pd.Series) -> None:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[panderm_seg] device={device}", flush=True)
    encoder = _encoder(device)
    batch = []
    for case_id in pending:
        path = paths.get(case_id)
        if path is None or not Path(path).is_file():
            print(f"[panderm_seg] skip {case_id}: image missing", flush=True)
            batch.append(_row(case_id, None, (0, 0)))
            continue
        thumb = open_thumbnail(path)
        thumb_size = (thumb.width, thumb.height)
        with Image.open(path) as opened:
            image = opened.convert("RGB")
            image.load()
            image = image.copy()
        try:
            energy = _patch_energy(encoder, image)
            mask14, pct = high_energy_mask(energy)
            full = _mask_on_thumbnail(mask14, image.size[0], image.size[1], thumb_size[0], thumb_size[1])
            box = bbox_from_mask(full)
        finally:
            image.close()
            thumb.close()
        batch.append(_row(case_id, box, thumb_size))
        kept = int(mask14.sum())
        print(f"[panderm_seg] {case_id} pct={pct} patches={kept} box={box}", flush=True)
    _append(batch)
    del encoder
    if device == "cuda":
        torch.cuda.empty_cache()


def _encoder(device: str):
    from edit_vlm.reasonedit.encoders.panderm import CHECKPOINT_NAME, WEIGHTS_DIR, PanDermEncoder

    path = WEIGHTS_DIR / CHECKPOINT_NAME
    if not path.is_file():
        raise FileNotFoundError(
            f"PanDerm checkpoint is not on disk: {path}. This editor does not download weights."
        )
    encoder = PanDermEncoder(device=device, checkpoint=str(path))
    encoder._load()
    return encoder


def _patch_energy(encoder, image: Image.Image) -> np.ndarray:
    """L2 distance of each 14x14 patch from the median patch vector.

    Matches ``PanDermEncoder._preprocess`` (resize 256, center crop 224,
    ImageNet norm) and reads ``forward_features``. The CLS token is dropped.
    """
    import torch

    with torch.no_grad():
        tokens = encoder._model.forward_features(encoder._preprocess([image]))
    if tokens.ndim != 3 or tokens.shape[1] != 1 + GRID * GRID:
        raise RuntimeError(f"expected CLS plus {GRID * GRID} patches, got {tuple(tokens.shape)}")
    flat = tokens[0, 1:].detach().float().cpu().numpy().reshape(GRID * GRID, -1)
    median = np.median(flat, axis=0)
    return np.linalg.norm(flat - median, axis=1).reshape(GRID, GRID)


def _resized_size(width: int, height: int) -> tuple[int, int]:
    """``(width, height)`` after torchvision ``Resize(256)`` (short side)."""
    if width <= height:
        return RESIZE_SHORT, int(RESIZE_SHORT * height / width)
    return int(RESIZE_SHORT * width / height), RESIZE_SHORT


def _mask_on_thumbnail(
    mask14: np.ndarray,
    orig_w: int,
    orig_h: int,
    thumb_w: int,
    thumb_h: int,
) -> np.ndarray:
    """Nearest-upsample the 14x14 map into the thumbnail's 224-crop window.

    The ViT never saw the resize border outside that center crop, so those
    thumbnail pixels stay 0. The returned mask is ``thumb_h`` by ``thumb_w``.
    """
    canvas = np.zeros((thumb_h, thumb_w), dtype=np.uint8)
    if thumb_w < 2 or thumb_h < 2 or not np.any(mask14):
        return canvas
    resized_w, resized_h = _resized_size(orig_w, orig_h)
    if resized_w < CROP or resized_h < CROP:
        scaled = Image.fromarray(mask14.astype(np.uint8) * 255).resize((thumb_w, thumb_h), Image.NEAREST)
        return (np.asarray(scaled) > 0).astype(np.uint8)
    left = int(round((resized_w - CROP) / 2.0))
    top = int(round((resized_h - CROP) / 2.0))
    x0 = left * thumb_w / float(resized_w)
    y0 = top * thumb_h / float(resized_h)
    x1 = (left + CROP) * thumb_w / float(resized_w)
    y1 = (top + CROP) * thumb_h / float(resized_h)
    xa = max(0, min(thumb_w - 1, int(np.floor(x0))))
    ya = max(0, min(thumb_h - 1, int(np.floor(y0))))
    xb = max(xa + 1, min(thumb_w, int(np.ceil(x1))))
    yb = max(ya + 1, min(thumb_h, int(np.ceil(y1))))
    scaled = Image.fromarray(mask14.astype(np.uint8) * 255).resize((xb - xa, yb - ya), Image.NEAREST)
    canvas[ya:yb, xa:xb] = (np.asarray(scaled) > 0).astype(np.uint8)
    return canvas


def _interior(binary: np.ndarray) -> list[np.ndarray]:
    return [comp for comp in _components(binary) if not _touches_border(comp)]


def _touches_border(comp: np.ndarray) -> bool:
    return bool(comp[0].any() or comp[-1].any() or comp[:, 0].any() or comp[:, -1].any())


def _components(binary: np.ndarray) -> list[np.ndarray]:
    labels = _label(np.asarray(binary, dtype=bool))
    return [labels == index for index in range(1, int(labels.max()) + 1)]


def _label(binary: np.ndarray) -> np.ndarray:
    """4-connected component ids. Background is 0."""
    height, width = binary.shape
    labels = np.zeros((height, width), dtype=np.int32)
    current = 0
    ys, xs = np.nonzero(binary)
    for y, x in zip(ys.tolist(), xs.tolist()):
        if labels[y, x] != 0:
            continue
        current += 1
        stack = [(y, x)]
        labels[y, x] = current
        while stack:
            cy, cx = stack.pop()
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if ny < 0 or nx < 0 or ny >= height or nx >= width:
                    continue
                if not binary[ny, nx] or labels[ny, nx] != 0:
                    continue
                labels[ny, nx] = current
                stack.append((ny, nx))
    return labels


def _row(case_id: str, box, size: tuple[int, int]) -> dict:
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
        "raw": RAW,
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
    fresh = pd.DataFrame(batch, columns=COLUMNS)
    fresh["case_id"] = fresh["case_id"].astype(str)
    if CACHE.is_file():
        old = pd.read_csv(CACHE)
        old["case_id"] = old["case_id"].astype(str)
        old = old.loc[~old["case_id"].isin(set(fresh["case_id"]))]
        fresh = pd.concat([old, fresh], ignore_index=True)
    fresh.to_csv(CACHE, index=False)
    print(f"[panderm_seg] cached {len(batch)} → {CACHE.name}", flush=True)
