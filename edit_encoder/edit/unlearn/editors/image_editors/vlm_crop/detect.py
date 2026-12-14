"""Ask a VLM for one lesion box on the 512 thumbnail.

The three boxed examples in ``examples/`` are the shots. ``DEFAULT_MODEL``
selects the backend (``gpt54``, ``opus48``, ``gpt53``). A call is cached in
``tmp/boxes.csv`` and a later fit skips ids already there. Delete that file,
or pass ``overwrite=True``, to ask again.

``refine`` draws that box on the thumbnail and asks whether to keep or move it.
That call does not write the cache.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

_REPO = Path(__file__).resolve().parents[6]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from edit_encoder.edit.unlearn.data import images
from edit_encoder.edit.unlearn.editors.image_editors._crop import clamp_box, crop_square, draw_box, open_thumbnail, square_box

EXAMPLES = Path(__file__).resolve().parent / "examples"
_LOCAL = Path(__file__).resolve().parents[1] / ".cache" / "vlm_crop"
BOXES = EXAMPLES / "boxes.csv"
CACHE = _LOCAL / "boxes.csv"
DEFAULT_MODEL = "gpt54"

SYSTEM = (
    "You box the colored lesion in one dermoscopy photograph. "
    "The photo has already been resized so its long side is at most 512 pixels. "
    "Coordinates are pixels of the image you are looking at, origin at the top left. "
    "First give a one-sentence reason, then the box. "
    "Format: REASON: <one sentence> BOX: X: <int> Y: <int> W: <int> H: <int>"
)

PROMPT = (
    "Draw one tight box around the colored lesion only. "
    "In each example, a black rectangle is already drawn, and the example label is that rectangle. "
    "Exclude the black circular rim, hair, the 3Gen or mm scale ticks, rulers, and purple ink. "
    "On the new image there is no rectangle. Return the box in the required format."
)

REFINE_PROMPT = (
    "The black rectangle is an annotation, not part of the photograph. "
    "It shows a previous box for the colored lesion. "
    "Keep that box when it already bounds only the lesion. "
    "Return a corrected box when it is too big, too small, off center, or includes "
    "the black circular rim, hair, the 3Gen or mm scale ticks, rulers, or purple ink. "
    "Ignore the rectangle stroke itself. Return the box in the required format."
)

_BOX = re.compile(
    r"X:\s*(-?\d+)\s+Y:\s*(-?\d+)\s+W:\s*(-?\d+)\s+H:\s*(-?\d+)",
    flags=re.IGNORECASE,
)


def load_examples() -> list[tuple[Image.Image, str]]:
    """Boxed thumbnails and the ``X Y W H`` label drawn on each one."""
    table = _example_table()
    shots = []
    for row in table.itertuples(index=False):
        path = EXAMPLES / f"ex_{row.case_id}.jpg"
        if not path.is_file():
            raise FileNotFoundError(f"Missing few-shot image {path}")
        label = f"X: {int(row.x)} Y: {int(row.y)} W: {int(row.w)} H: {int(row.h)}"
        shots.append((Image.open(path).convert("RGB"), label))
    return shots


def parse_box(text: str) -> tuple[int, int, int, int] | None:
    """``X Y W H`` from a model reply, or ``None`` when the line is missing."""
    match = _BOX.search(text or "")
    if not match:
        return None
    return tuple(int(part) for part in match.groups())


def preview(case_id: str, client=None, *, model: str = DEFAULT_MODEL) -> dict:
    """One VLM call. Writes the row into ``tmp/boxes.csv`` and returns the drawing.

    ``model`` selects the VLM backend (``gpt54``, ``opus48``, ``gpt53``).
    ``thumb`` is the thumbnail with the returned box. ``crop`` is the square
    that the encoder would see, taken from the original file.
    """
    case_id, path = _case(case_id)
    if client is None:
        client = _client(model)
    thumb = open_thumbnail(path)
    raw = _ask(client, thumb, load_examples(), model=model)
    parsed = _accept(parse_box(raw), thumb.size)
    row = _row(case_id, parsed, thumb.size, raw)
    _append([row])
    drawn = thumb
    square = None
    if row["ok"] == 1:
        drawn = draw_box(thumb, row["x"], row["y"], row["w"], row["h"])
        x0, y0, side = square_box(row["x"], row["y"], row["w"], row["h"], thumb.width, thumb.height)
        drawn = draw_box(drawn, x0, y0, side, side, width=1)
        square = crop_square(path, row["x"], row["y"], row["w"], row["h"], thumb.width, thumb.height)
    return {
        "case_id": case_id,
        "raw": raw,
        "ok": row["ok"],
        "box": None if row["ok"] != 1 else (row["x"], row["y"], row["w"], row["h"]),
        "thumb": drawn,
        "crop": square,
    }


def refine(
    case_id: str,
    box: tuple[int, int, int, int],
    client=None,
    *,
    model: str = DEFAULT_MODEL,
    max_rounds: int = 3,
    tol: int = 5,
) -> dict:
    """Iterative refinement. Draws the current box and asks the VLM to keep or move it.

    ``model`` selects the backend (``gpt54``, ``opus48``, ``gpt53``).
    Stops early when every coordinate shifts by fewer than ``tol`` pixels.
    Does not write ``tmp/boxes.csv``. On the returned thumbnail the initial
    box is black and the final box is red. ``chain`` records every intermediate box.
    """
    case_id, path = _case(case_id)
    if client is None:
        client = _client(model)
    thumb = open_thumbnail(path)
    shots = load_examples()
    current = tuple(int(v) for v in box)
    first = current
    chain = [{"round": 0, "box": first, "raw": None}]
    for step in range(1, max_rounds + 1):
        asked = draw_box(thumb, *current)
        raw = _ask(client, asked, shots, REFINE_PROMPT, model=model)
        parsed = _accept(parse_box(raw), thumb.size)
        proposed = current if parsed is None else parsed
        chain.append({"round": step, "box": proposed, "raw": raw})
        if _converged(current, proposed, tol):
            current = proposed
            break
        current = proposed
    drawn = draw_box(thumb, *first)
    drawn = draw_box(drawn, *current, color="red", width=2)
    x0, y0, side = square_box(*current, thumb.width, thumb.height)
    drawn = draw_box(drawn, x0, y0, side, side, color="red", width=1)
    return {
        "case_id": case_id,
        "raw": chain[-1]["raw"],
        "ok": 1,
        "box": current,
        "changed": current != first,
        "chain": chain,
        "thumb": drawn,
        "crop": crop_square(path, *current, thumb.width, thumb.height),
    }


def _converged(a: tuple, b: tuple, tol: int) -> bool:
    return all(abs(int(ai) - int(bi)) < tol for ai, bi in zip(a, b))


def detect_frame(
    frame: pd.DataFrame,
    *,
    max_images: int = 0,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Box every requested row. Ids already in ``tmp/boxes.csv`` are not sent again."""
    if overwrite and CACHE.is_file():
        CACHE.unlink()
    frame = frame.copy()
    frame["case_id"] = frame["case_id"].astype(str)
    targets = frame["case_id"].tolist()
    if max_images > 0:
        targets = targets[: int(max_images)]
    done = _done()
    pending = [case_id for case_id in targets if case_id not in done]
    print(f"[vlm_crop] {len(pending)} images to box, {len(done)} already cached")
    if pending:
        paths = frame.drop_duplicates("case_id").set_index("case_id")["path"]
        known = _example_table().set_index("case_id")
        client = None
        shots = None
        batch = []
        for case_id in pending:
            path = paths.get(case_id)
            if path is None or not Path(path).is_file():
                print(f"[vlm_crop] skip {case_id}: image missing")
                continue
            if case_id in known.index:
                src = known.loc[case_id]
                batch.append(_row(
                    case_id,
                    (int(src.x), int(src.y), int(src.w), int(src.h)),
                    (int(src.thumb_w), int(src.thumb_h)),
                    "few-shot example",
                ))
                continue
            thumb = open_thumbnail(path)
            if client is None:
                client = _client()
                shots = load_examples()
            try:
                raw = _ask(client, thumb, shots)
            except Exception as exc:
                raw = f"ERROR: {exc}"
                print(f"[vlm_crop] {case_id}: {exc}")
            parsed = _accept(parse_box(raw), thumb.size)
            batch.append(_row(case_id, parsed, thumb.size, raw))
            thumb.close()
            if len(batch) >= 10:
                _append(batch)
                batch = []
        if batch:
            _append(batch)
    if not CACHE.is_file():
        return pd.DataFrame(columns=["case_id", "x", "y", "w", "h", "thumb_w", "thumb_h", "ok", "raw"])
    table = pd.read_csv(CACHE)
    table["case_id"] = table["case_id"].astype(str)
    return table.loc[table["case_id"].isin(targets)].drop_duplicates("case_id")


def _example_table() -> pd.DataFrame:
    if not BOXES.is_file():
        raise FileNotFoundError(f"Missing few-shot table {BOXES}")
    table = pd.read_csv(BOXES)
    table["case_id"] = table["case_id"].astype(str)
    return table


def _client(model: str = DEFAULT_MODEL):
    from edit_encoder.edit.unlearn.label_spurious.clients import MODELS

    make_client, _ = MODELS[model]
    return make_client()


def _ask(client, image: Image.Image, examples: list[tuple[Image.Image, str]], prompt: str = PROMPT, *, model: str = DEFAULT_MODEL) -> str:
    from edit_encoder.edit.unlearn.label_spurious.clients import MODELS

    _, query_fn = MODELS[model]
    return query_fn(client, image, SYSTEM, prompt, max_tokens=160, examples=examples)


def _accept(box: tuple[int, int, int, int] | None, size: tuple[int, int]) -> tuple[int, int, int, int] | None:
    if box is None:
        return None
    return clamp_box(*box, size[0], size[1])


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


def _case(case_id: str) -> tuple[str, str]:
    frame = images()
    frame["case_id"] = frame["case_id"].astype(str)
    hit = frame.loc[frame["case_id"] == str(case_id)]
    if hit.empty:
        raise FileNotFoundError(f"No dscope image for {case_id}")
    return str(case_id), str(hit.iloc[0]["path"])


def _done() -> set[str]:
    if not CACHE.is_file():
        return set()
    table = pd.read_csv(CACHE)
    if "case_id" not in table.columns:
        return set()
    return set(table["case_id"].astype(str))


def _append(batch: list[dict]) -> None:
    """Upsert rows so a second try of the same case replaces the old box."""
    _LOCAL.mkdir(parents=True, exist_ok=True)
    fresh = pd.DataFrame(batch)
    fresh["case_id"] = fresh["case_id"].astype(str)
    if CACHE.is_file():
        old = pd.read_csv(CACHE)
        old["case_id"] = old["case_id"].astype(str)
        old = old.loc[~old["case_id"].isin(set(fresh["case_id"]))]
        fresh = pd.concat([old, fresh], ignore_index=True)
    fresh.to_csv(CACHE, index=False)
    print(f"[vlm_crop] cached {len(batch)} → {CACHE.name}")
