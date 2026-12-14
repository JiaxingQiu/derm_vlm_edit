"""Square lesion crop for a retrieval key.

``yolo_lesion`` and ``malvil`` are the detectors already used by
``edit_encoder``. A miss keeps the original image. Crops are cached under
``data/retrieval_crops/{detector}/{case_id}.jpg``.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

CACHE_ROOT = REPO / "data" / "retrieval_crops"
DETECTORS = ("yolo_lesion", "malvil")


def apply_crop(rows, detector: str) -> None:
    """Replace ``key_image`` with a cached square crop. In place."""
    detector = _detector(detector)
    n_box = n_miss = n_cache = 0
    for row in rows:
        src = row.get("key_image") or row.get("image")
        if not src:
            n_miss += 1
            continue
        dest, status = crop_file(src, row.get("case_id") or "case", detector)
        row["key_image"] = dest
        if status == "cached":
            n_cache += 1
        elif status == "boxed":
            n_box += 1
        else:
            n_miss += 1
    print(
        f"[crop] {detector}: {n_box} boxed, {n_cache} cached, {n_miss} kept original",
        flush=True,
    )


def crop_file(source, case_id: str, detector: str) -> tuple[str, str]:
    """Return ``(path, status)``. Status is ``cached``, ``boxed``, or ``miss``."""
    detector = _detector(detector)
    dest = CACHE_ROOT / detector / f"{case_id}.jpg"
    if dest.is_file():
        return str(dest), "cached"
    box, thumb = _box(detector, source)
    if box is None:
        return str(source), "miss"
    from edit_encoder.edit.unlearn.editors.image_editors._crop import crop_square

    image = crop_square(source, box[0], box[1], box[2], box[3], thumb[0], thumb[1])
    dest.parent.mkdir(parents=True, exist_ok=True)
    image.save(dest, quality=95)
    return str(dest), "boxed"


def _detector(name: str) -> str:
    name = (name or "").strip()
    if name not in DETECTORS:
        raise ValueError(f"crop detector must be one of {DETECTORS}, got {name!r}")
    return name


def _box(detector: str, source):
    from edit_encoder.edit.unlearn.editors.image_editors._crop import open_thumbnail

    thumb = open_thumbnail(source)
    width, height = thumb.size
    try:
        if detector == "yolo_lesion":
            from edit_encoder.edit.unlearn.editors.image_editors.yolo_lesion.detect import _detect_one, _load
            box, _raw = _detect_one(_load(), source, width, height)
        else:
            from edit_encoder.edit.unlearn.editors.image_editors.malvil.detect import _detect_one, _load
            box, _raw = _detect_one(_load(), thumb)
    finally:
        thumb.close()
    return box, (width, height)
