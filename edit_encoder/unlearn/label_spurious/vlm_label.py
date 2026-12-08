"""Yes/no VLM labeling for artifacts that are not a pixel score.

One artifact per call. Answers are majority-voted across models and appended
to ``results/{name}.csv`` so a run can resume.
"""

from __future__ import annotations

import re

import pandas as pd
from PIL import Image
from tqdm import tqdm

from edit_encoder.unlearn.label_spurious.clients import MODELS
from edit_encoder.unlearn.label_spurious.io import RESULTS, load_cases

SYSTEM = (
    "You label one non-pathological imaging artifact in a dermoscopy photograph. "
    "Answer with a single word: YES or NO."
)


def label_yes_no(
    name: str,
    prompt: str,
    frame: pd.DataFrame | None = None,
    models: tuple[str, ...] = ("gpt54", "opus48"),
    max_images: int = 0,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Label ``name`` and return every row saved so far."""
    for model in models:
        if model not in MODELS:
            raise ValueError(f"Unknown model {model!r}. Available: {sorted(MODELS)}")
    frame = load_cases() if frame is None else frame
    out_path = RESULTS / f"{name}.csv"
    raw_path = RESULTS / f"{name}_raw.csv"
    if overwrite:
        out_path.unlink(missing_ok=True)
        raw_path.unlink(missing_ok=True)

    done = set()
    if out_path.is_file():
        done = set(pd.read_csv(out_path)["case_id"].astype(str))
        print(f"[{name}] resuming: {len(done)} already labeled")

    pending = frame.loc[~frame["case_id"].astype(str).isin(done)].reset_index(drop=True)
    if max_images > 0:
        pending = pending.head(max_images)
    print(f"[{name}] {len(pending)} images with {list(models)}")
    if pending.empty:
        return _read(out_path)

    clients = {model: MODELS[model][0]() for model in models}
    batch, raw_batch = [], []
    for row in tqdm(pending.itertuples(index=False), total=len(pending), desc=name):
        case_id = str(row.case_id)
        try:
            image = Image.open(row.path).convert("RGB")
        except Exception as exc:
            print(f"[SKIP] {case_id}: {exc}")
            continue
        votes = {}
        for model in models:
            try:
                text = MODELS[model][1](clients[model], image, SYSTEM, prompt, max_tokens=16)
                votes[model] = _yes_no(text)
            except Exception as exc:
                text = f"ERROR: {exc}"
                votes[model] = -1
                print(f"[ERR] {case_id} {model}: {exc}")
            raw_batch.append({"case_id": case_id, "model": model, "raw": text})
        image.close()
        counted = [vote for vote in votes.values() if vote >= 0]
        if not counted:
            label = -1
        else:
            yes = sum(vote == 1 for vote in counted)
            label = 1 if yes > len(counted) / 2 else 0 if yes < len(counted) / 2 else -1
        batch.append({"case_id": case_id, name: label, **{f"{name}_{model}": votes[model] for model in models}})
        if len(batch) >= 10:
            _append(out_path, raw_path, batch, raw_batch)
            batch, raw_batch = [], []
    if batch:
        _append(out_path, raw_path, batch, raw_batch)
    return _read(out_path)


def _yes_no(text: str) -> int:
    match = re.search(r"\b(YES|NO)\b", text or "", flags=re.IGNORECASE)
    if match is None:
        return -1
    return 1 if match.group(1).upper() == "YES" else 0


def _append(out_path, raw_path, batch, raw_batch) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(batch).to_csv(out_path, mode="a", header=not out_path.is_file(), index=False)
    pd.DataFrame(raw_batch).to_csv(raw_path, mode="a", header=not raw_path.is_file(), index=False)
    print(f"[label] checkpoint +{len(batch)}")


def _read(path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    table = pd.read_csv(path)
    table["case_id"] = table["case_id"].astype(str)
    return table
