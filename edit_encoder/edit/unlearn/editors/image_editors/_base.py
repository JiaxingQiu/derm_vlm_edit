"""Shared fit / apply for an editor that crops the image, then embeds the crop.

``fit`` detects boxes, square-crops, and stores frozen-encoder embeddings.
``apply`` only scores kNN retrieval. Diagnosis labels are read at score time.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[5]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from edit_encoder.edit.shared.cache import run_dir, save_embeddings
from edit_encoder.edit.shared.eval import print_table, retrieval_metrics
from edit_encoder.edit.shared.split import get_split
from edit_encoder.edit.unlearn.data import images
from edit_encoder.edit.unlearn.editors.image_editors._crop import crop_square

CACHE_ROOT = Path(__file__).resolve().parent / ".cache"

_KS = (1, 5, 10)


class ImageEditor:
    """One crop mode. Subclasses set ``mode`` and implement ``detect``."""

    direction = "unlearn"
    mode = ""

    def __init__(self):
        if not self.mode:
            raise ValueError("ImageEditor subclass must set mode")
        self.name = f"image_editors_{self.mode}"

    def detect(
        self,
        frame: pd.DataFrame,
        *,
        max_images: int = 0,
        overwrite: bool = False,
    ) -> pd.DataFrame:
        """Rows with ``case_id, x, y, w, h, thumb_w, thumb_h, ok``.

        ``x, y, w, h`` are pixels on the thumbnail (long side at most 512).
        ``ok`` is 1 when the box is usable.
        """
        raise NotImplementedError(f"{self.name} has no detect()")

    def boxes(
        self,
        *,
        max_images: int = 0,
        overwrite: bool = False,
    ) -> pd.DataFrame:
        """Aligned boxes for every image. Does not encode."""
        frame = _frame()
        detected = self.detect(frame, max_images=max_images, overwrite=overwrite)
        return _align(frame, detected, max_images=max_images)

    def fit(
        self,
        *,
        encoder: str = "panderm",
        seed: int = 42,
        device: str | None = None,
        batch_size: int = 32,
        eval_batch: int | None = None,
        overwrite: bool = False,
        max_images: int = 0,
        **_ignored,
    ) -> Path:
        """Cache boxes and cropped embeddings. A small ``max_images`` uses its own folder."""
        del seed
        from edit_encoder.edit.unlearn.train import _device

        encoder = encoder.lower().strip()
        device = _device(device)
        frame = _frame()
        boxes = self.detect(frame, max_images=max_images, overwrite=overwrite)
        kept = _align(frame, boxes, max_images=max_images)
        folder = run_dir(self.direction, _run_name(self.name, encoder, max_images))
        folder.mkdir(parents=True, exist_ok=True)
        kept.to_csv(folder / "boxes.csv", index=False)
        ids = kept["case_id"].astype(str).tolist()
        cached = _cached(folder, ids)
        if cached is not None and not overwrite:
            print(f"[{self.name}] reusing cropped embeddings ({len(ids)})")
            return folder
        embeddings = _encode(kept, encoder, device, eval_batch or batch_size)
        n_ok = int((kept["ok"].astype(int) == 1).sum())
        save_embeddings(
            self.direction,
            folder.name,
            "dscope",
            embeddings,
            ids,
            meta={
                "base": encoder,
                "editor": self.name,
                "mode": self.mode,
                "n_ok": n_ok,
                "n_fallback": int(len(kept) - n_ok),
            },
        )
        print(f"[{self.name}] cropped {n_ok}/{len(kept)} images → {folder}")
        return folder

    def apply(
        self,
        checkpoint: Path | None = None,
        *,
        encoder: str = "panderm",
        seed: int = 42,
        device: str | None = None,
        batch_size: int = 32,
        eval_batch: int | None = None,
        ks: tuple[int, ...] = _KS,
        max_images: int = 0,
        **_ignored,
    ) -> dict:
        """Score cached cropped embeddings. ``orig`` is the uncropped encoder when it is cached."""
        del device, batch_size, eval_batch
        encoder = encoder.lower().strip()
        folder = Path(checkpoint) if checkpoint else run_dir(self.direction, _run_name(self.name, encoder, max_images))
        embeddings, case_ids = _load_cached(folder)
        frame = _frame_for(case_ids)
        diagnoses = _y16(frame)
        split = get_split(seed)
        masks = {part: _mask(frame, split[part]) for part in ("train", "val", "test")}
        after = {
            part: retrieval_metrics(embeddings[masks[part]], diagnoses[masks[part]], ks)
            for part in ("train", "val", "test")
            if int(masks[part].sum()) > 1
        }
        frozen = _frozen(encoder, case_ids)
        orig = {}
        if frozen is not None:
            for part in ("train", "val", "test"):
                if int(masks[part].sum()) > 1:
                    orig[part] = retrieval_metrics(frozen[masks[part]], diagnoses[masks[part]], ks)
        n_ok = _n_ok(folder, case_ids)
        report = {
            "encoder": encoder,
            "name": folder.name,
            "editor": self.name,
            "mode": self.mode,
            "n": int(len(frame)),
            "n_ok": n_ok,
            "seed": int(seed),
            "orig": orig,
            "after": after,
        }
        print(f"\n[{self.name}] n={len(frame)}  boxed={n_ok}")
        if orig:
            print_table(self.name, f"{encoder}  original (no crop)", orig, ks)
        print_table(self.name, f"{encoder}  after crop", after, ks)
        out = folder / "knn.json"
        out.write_text(json.dumps(report, indent=2))
        print(f"[{self.name}] saved {out}")
        return report


def _run_name(name: str, encoder: str, max_images: int) -> str:
    run = f"{name}-{encoder}"
    if max_images > 0:
        run = f"{run}-n{int(max_images)}"
    return run


def _frame() -> pd.DataFrame:
    frame = images()
    frame["case_id"] = frame["case_id"].astype(str)
    return frame.sort_values("case_id").reset_index(drop=True)


def _align(frame: pd.DataFrame, boxes: pd.DataFrame, *, max_images: int) -> pd.DataFrame:
    needed = ("case_id", "x", "y", "w", "h", "thumb_w", "thumb_h", "ok")
    missing = [column for column in needed if column not in boxes.columns]
    if missing:
        raise ValueError(f"detect() is missing columns: {missing}")
    boxes = boxes.copy()
    boxes["case_id"] = boxes["case_id"].astype(str)
    order = frame["case_id"].astype(str).tolist()
    if max_images > 0:
        order = order[: int(max_images)]
    got = set(boxes["case_id"])
    absent = [case_id for case_id in order if case_id not in got]
    if absent:
        raise FileNotFoundError(f"detect() returned no box for {len(absent)} images, first: {absent[0]}")
    table = boxes.drop_duplicates("case_id").set_index("case_id").loc[order].reset_index()
    paths = frame.drop_duplicates("case_id").set_index("case_id")["path"]
    table["path"] = table["case_id"].map(paths)
    if table["path"].isna().any():
        raise FileNotFoundError("a boxed case_id has no image path")
    return table


def _encode(frame: pd.DataFrame, encoder: str, device: str, batch_size: int) -> np.ndarray:
    from edit_vlm.reasonedit.encoders import get_image_encoder
    from data_norm.image_norm import load_rgb

    model = get_image_encoder(encoder, device=device)
    rows = []
    step = max(int(batch_size), 1)
    records = list(frame.itertuples(index=False))
    print(f"[{encoder}] encoding {len(records)} image crops")
    for start in range(0, len(records), step):
        batch = []
        for row in records[start:start + step]:
            if int(row.ok) == 1:
                batch.append(crop_square(row.path, row.x, row.y, row.w, row.h, int(row.thumb_w), int(row.thumb_h)))
            else:
                batch.append(load_rgb(row.path))
        rows.append(model.encode(batch).detach().cpu().numpy().astype(np.float32))
        for image in batch:
            image.close()
        print(f"[{encoder}] {min(start + step, len(records))}/{len(records)}", flush=True)
    return np.concatenate(rows, axis=0)


def _cached(folder: Path, case_ids: list[str]) -> np.ndarray | None:
    emb_path = folder / "dscope_embeddings.npy"
    id_path = folder / "dscope_case_ids.npy"
    if not emb_path.is_file() or not id_path.is_file():
        return None
    cached_ids = [str(case_id) for case_id in np.load(id_path, allow_pickle=True).tolist()]
    if cached_ids != list(case_ids):
        return None
    return np.load(emb_path)


def _load_cached(folder: Path) -> tuple[np.ndarray, list[str]]:
    emb_path = folder / "dscope_embeddings.npy"
    id_path = folder / "dscope_case_ids.npy"
    if not emb_path.is_file() or not id_path.is_file():
        raise FileNotFoundError(f"No cropped embeddings at {folder}. Fit the image editor first.")
    case_ids = [str(case_id) for case_id in np.load(id_path, allow_pickle=True).tolist()]
    embeddings = np.load(emb_path)
    if len(embeddings) != len(case_ids):
        raise ValueError(f"embeddings and case ids disagree in {folder}")
    return embeddings, case_ids


def _frame_for(case_ids: list[str]) -> pd.DataFrame:
    frame = _frame().drop_duplicates("case_id").set_index("case_id")
    missing = [case_id for case_id in case_ids if case_id not in frame.index]
    if missing:
        raise FileNotFoundError(f"{len(missing)} cropped ids are not in the image table, first: {missing[0]}")
    return frame.loc[case_ids].reset_index()


def _y16(frame: pd.DataFrame) -> np.ndarray:
    from utils.cases import cases

    diagnoses = cases("dscope")
    diagnoses["case_id"] = diagnoses["case_id"].astype(str)
    by_id = diagnoses.drop_duplicates("case_id").set_index("case_id")["y16"].astype(str)
    return frame["case_id"].astype(str).map(by_id).to_numpy()


def _mask(frame: pd.DataFrame, ids: list[str]) -> np.ndarray:
    held = set(ids)
    stems = frame["case_id"].astype(str)
    paths = frame["path"].map(lambda path: Path(path).stem)
    return (stems.isin(held) | paths.isin(held)).to_numpy()


def _frozen(encoder: str, case_ids: list[str]) -> np.ndarray | None:
    """Uncropped embeddings written by the residual editor, aligned to ``case_ids``."""
    folder = run_dir("unlearn", f"frozen-{encoder}")
    emb_path = folder / "frozen_embeddings.npy"
    id_path = folder / "frozen_case_ids.npy"
    if not emb_path.is_file() or not id_path.is_file():
        print(f"[{encoder}] no frozen cache at {folder}; orig retrieval is skipped")
        return None
    cached_ids = [str(case_id) for case_id in np.load(id_path, allow_pickle=True).tolist()]
    index = {case_id: i for i, case_id in enumerate(cached_ids)}
    missing = [case_id for case_id in case_ids if case_id not in index]
    if missing:
        print(f"[{encoder}] frozen cache is missing {len(missing)} ids; orig retrieval is skipped")
        return None
    return np.load(emb_path)[[index[case_id] for case_id in case_ids]]


def _n_ok(folder: Path, case_ids: list[str]) -> int:
    path = folder / "boxes.csv"
    if not path.is_file():
        return len(case_ids)
    table = pd.read_csv(path)
    if "ok" not in table.columns:
        return len(case_ids)
    table["case_id"] = table["case_id"].astype(str)
    table = table.drop_duplicates("case_id").set_index("case_id")
    present = [case_id for case_id in case_ids if case_id in table.index]
    return int((table.loc[present, "ok"].astype(int) == 1).sum())
