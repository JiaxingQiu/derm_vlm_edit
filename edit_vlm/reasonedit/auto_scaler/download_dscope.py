"""Download a small public ISIC dermoscopic subset for the dscope scaler.

Fifty dermoscopic images, each paired with its diagnosis. The metadata
matches the COCO loader: ``[{filename, caption}, ...]``. Images are drawn
across public ISIC collections so the subset is not one camera or one study.
A second call keeps a complete subset in place.

    python -m edit_vlm.reasonedit.auto_scaler.download_dscope
"""

from __future__ import annotations

import io
import json
import random
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

DATA_DIR = Path(__file__).resolve().parent / "data_dscope"
METADATA_FILE = DATA_DIR / "metadata.json"
API = "https://api.isic-archive.com/api/v2"
QUERY = "image_type:dermoscopic"
DEFAULT_N = 50
DEFAULT_SEED = 42
_PER_COLLECTION = 15
_TIMEOUT = 30
_DIAGNOSIS_KEYS = (
    "diagnosis_5",
    "diagnosis_4",
    "diagnosis_3",
    "diagnosis_2",
    "diagnosis_1",
)


def _existing(n: int) -> bool:
    if not METADATA_FILE.exists():
        return False
    from .download import load_pairs

    images, _ = load_pairs(METADATA_FILE, DATA_DIR)
    return len(images) >= n


def _get(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "derm-vlm-edit"})
    with urllib.request.urlopen(request, timeout=_TIMEOUT) as response:
        return json.loads(response.read().decode("utf-8"))


def _caption(row: dict) -> str:
    clinical = ((row.get("metadata") or {}).get("clinical") or {})
    for key in _DIAGNOSIS_KEYS:
        value = str(clinical.get(key) or "").strip()
        if value and value.lower() not in {"none", "null"}:
            return value
    return ""


def _public_collections() -> list:
    url = f"{API}/collections/?limit=100"
    rows = []
    while url:
        page = _get(url)
        rows.extend(page.get("results") or [])
        url = page.get("next")
    return [row for row in rows if row.get("public")]


def _search(collection_id: int) -> list:
    params = urllib.parse.urlencode({
        "collections": collection_id,
        "query": QUERY,
        "limit": _PER_COLLECTION,
    })
    page = _get(f"{API}/images/search/?{params}")
    usable = []
    for row in page.get("results") or []:
        acquisition = ((row.get("metadata") or {}).get("acquisition") or {})
        if acquisition.get("image_type") != "dermoscopic":
            continue
        caption = _caption(row)
        url = ((row.get("files") or {}).get("full") or {}).get("url")
        isic_id = (row.get("isic_id") or "").strip()
        if not caption or not url or not isic_id:
            continue
        usable.append({
            "isic_id": isic_id,
            "url": url,
            "caption": caption,
            "license": row.get("copyright_license") or "",
            "attribution": row.get("attribution") or "",
        })
    return usable


def _sample(n: int, seed: int) -> list:
    print("[auto_scaler] listing public ISIC collections")
    buckets = []
    for coll in _public_collections():
        try:
            rows = _search(coll["id"])
        except Exception as exc:
            print(f"  skip collection {coll.get('id')}: {exc}")
            continue
        if rows:
            buckets.append(rows)
    rng = random.Random(seed)
    rng.shuffle(buckets)
    for bucket in buckets:
        rng.shuffle(bucket)
    picked = []
    seen = set()
    while len(picked) < n and any(buckets):
        for bucket in buckets:
            if not bucket:
                continue
            item = bucket.pop()
            if item["isic_id"] in seen:
                continue
            seen.add(item["isic_id"])
            picked.append(item)
            if len(picked) >= n:
                break
        buckets = [bucket for bucket in buckets if bucket]
    if len(picked) < n:
        raise RuntimeError(
            f"Need {n} dermoscopic images, found {len(picked)} across public ISIC collections"
        )
    return picked


def _save_image(url: str, dest: Path) -> bool:
    request = urllib.request.Request(url, headers={"User-Agent": "derm-vlm-edit"})
    try:
        with urllib.request.urlopen(request, timeout=_TIMEOUT) as response:
            raw = response.read()
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        dest.parent.mkdir(parents=True, exist_ok=True)
        image.save(dest, format="JPEG")
        return True
    except Exception as exc:
        print(f"  skip {url}: {exc}")
        return False


def download(n: int = DEFAULT_N, seed: int = DEFAULT_SEED, force: bool = False) -> Path:
    """Save ``n`` diagnosis-labeled dermoscopic images under ``data_dscope``. Idempotent."""
    if not force and _existing(n):
        print(f"[auto_scaler] {n} dermoscopic images already in {DATA_DIR}")
        return METADATA_FILE

    chosen = _sample(n, seed)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    metadata = []
    for item in chosen:
        filename = f"{item['isic_id']}.jpg"
        dest = DATA_DIR / filename
        if dest.exists() or _save_image(item["url"], dest):
            if not dest.exists():
                continue
            metadata.append({
                "filename": filename,
                "caption": item["caption"],
                "url": item["url"],
                "isic_id": item["isic_id"],
                "license": item["license"],
                "attribution": item["attribution"],
            })
            print(f"  [{len(metadata)}/{n}] {item['isic_id']}  {item['caption']}")
    if len(metadata) < n:
        raise RuntimeError(f"Need {n} dermoscopic images, saved {len(metadata)}")
    METADATA_FILE.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[auto_scaler] Saved {len(metadata)} images → {DATA_DIR}")
    return METADATA_FILE


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Download an ISIC dermoscopic subset for auto_scaler")
    ap.add_argument("--n", type=int, default=DEFAULT_N)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    download(n=args.n, seed=args.seed, force=args.force)
