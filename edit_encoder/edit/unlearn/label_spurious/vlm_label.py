"""Yes/no VLM labeling with optional few-shot examples.

Each model writes ``tmp/{name}_{model}.csv``. A rerun skips case ids already
in that file. Delete the file to start over.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

from edit_encoder.edit.unlearn.label_spurious.clients import MODELS
from edit_encoder.edit.unlearn.label_spurious.io import TMP, load_cases

SYSTEM = (
    "You label one non-pathological imaging artifact in a dermoscopy photograph. "
    "First give a one-sentence reason, then your answer. "
    "Format: REASON: <one sentence> ANSWER: YES or NO"
)

EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"


def load_examples(name: str) -> list[tuple[Image.Image, str]] | None:
    """Load few-shot examples: 2 YES + 2 NO images if they exist.

    Expected files in ``examples/``:
        {name}_yes1.jpg, {name}_yes2.jpg   — event images
        {name}_no1.jpg,  {name}_no2.jpg    — clean images
    Returns None if any file is missing (falls back to 0-shot).
    """
    paths = {
        "YES": [EXAMPLES_DIR / f"{name}_yes1.jpg", EXAMPLES_DIR / f"{name}_yes2.jpg"],
        "NO": [EXAMPLES_DIR / f"{name}_no1.jpg", EXAMPLES_DIR / f"{name}_no2.jpg"],
    }
    for label, pair in paths.items():
        for p in pair:
            if not p.is_file():
                return None
    examples = []
    for label, pair in paths.items():
        for p in pair:
            examples.append((Image.open(p).convert("RGB"), label))
    return examples


def label_yes_no(
    name: str,
    prompt: str,
    frame: pd.DataFrame | None = None,
    models: tuple[str, ...] = ("gpt54",),
    max_images: int = 0,
    examples: list[tuple[Image.Image, str]] | None = None,
    few_shot: bool | None = None,
) -> pd.DataFrame:
    """Label ``name`` with each model and return the rows saved for those models.

    ``few_shot=None`` (default): auto-detect from examples/ folder.
    ``few_shot=False``: force 0-shot even if examples exist.
    ``few_shot=True``: require examples, error if missing.
    """
    for model in models:
        if model not in MODELS:
            raise ValueError(f"Unknown model {model!r}. Available: {sorted(MODELS)}")
    frame = load_cases() if frame is None else frame

    if few_shot is False:
        examples = None
    elif examples is None:
        examples = load_examples(name)
        if few_shot is True and examples is None:
            raise FileNotFoundError(
                f"Few-shot requested but examples/{name}_yes1.jpg etc. not found"
            )
    n_shot = len(examples) if examples else 0
    print(f"[{name}] {n_shot}-shot prompting")

    tables = [
        _label_model(name, prompt, frame, model, max_images, examples)
        for model in models
    ]
    labeled = tables[0]
    for table in tables[1:]:
        labeled = labeled.merge(table, on="case_id", how="outer")
    return labeled


def _yes_no(text: str) -> int:
    answer = re.search(r"ANSWER:\s*(YES|NO)\b", text or "", flags=re.IGNORECASE)
    if answer:
        return 1 if answer.group(1).upper() == "YES" else 0
    fallback = re.search(r"\b(YES|NO)\b", text or "", flags=re.IGNORECASE)
    if fallback:
        return 1 if fallback.group(1).upper() == "YES" else 0
    return -1


def _label_model(name, prompt, frame, model, max_images, examples) -> pd.DataFrame:
    """Write ``tmp/{name}_{model}.csv`` and return it."""
    column = f"{name}_{model}"
    out_path = TMP / f"{name}_{model}.csv"
    raw_path = TMP / f"{name}_{model}_raw.csv"
    done = set()
    if out_path.is_file():
        saved = pd.read_csv(out_path)
        done = set(saved["case_id"].astype(str))
        print(f"[{name} {model}] resuming: {len(done)} already labeled")
    pending = [
        (str(row.case_id), row.path)
        for row in frame.itertuples(index=False)
        if str(row.case_id) not in done
    ]
    if max_images > 0:
        pending = pending[:max_images]
    print(f"[{name}] {len(pending)} images still needed for {model} -> {out_path.name}")
    if not pending:
        return _read(out_path)

    client = MODELS[model][0]()
    batch, raw_batch = [], []
    for case_id, path in tqdm(pending, desc=f"{name}:{model}"):
        try:
            image = Image.open(path).convert("RGB")
            image.thumbnail((512, 512))
        except Exception as exc:
            print(f"[SKIP] {case_id}: {exc}")
            continue
        try:
            text = MODELS[model][1](client, image, SYSTEM, prompt, max_tokens=80, examples=examples)
            vote = _yes_no(text)
        except Exception as exc:
            text = f"ERROR: {exc}"
            vote = -1
            print(f"[ERR] {case_id} {model}: {exc}")
        image.close()
        batch.append({"case_id": case_id, column: vote})
        raw_batch.append({"case_id": case_id, "raw": text})
        if len(batch) >= 10:
            _append(out_path, raw_path, batch, raw_batch)
            batch, raw_batch = [], []
    if batch:
        _append(out_path, raw_path, batch, raw_batch)
    return _read(out_path)


def _append(out_path, raw_path, batch, raw_batch) -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(batch).to_csv(out_path, mode="a", header=not out_path.is_file(), index=False)
    pd.DataFrame(raw_batch).to_csv(raw_path, mode="a", header=not raw_path.is_file(), index=False)
    print(f"[label] checkpoint +{len(batch)} -> {out_path.name}")


def _read(path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    table = pd.read_csv(path)
    table["case_id"] = table["case_id"].astype(str)
    return table


# ---------------------------------------------------------------------------
# Multi-class labeling (N classes instead of YES/NO)
# ---------------------------------------------------------------------------

def load_examples_multi(
    name: str,
    classes: tuple[str, ...],
    per_class: int = 2,
) -> list[tuple[Image.Image, str]] | None:
    """Load few-shot examples for N classes.

    Expected files in ``examples/``::

        {name}_{class}1.jpg  ...  {name}_{class}{per_class}.jpg

    for each class (lowercased).  Returns ``None`` if any file is missing
    (falls back to 0-shot).
    """
    examples: list[tuple[Image.Image, str]] = []
    for cls in classes:
        for i in range(1, per_class + 1):
            p = EXAMPLES_DIR / f"{name}_{cls.lower()}{i}.jpg"
            if not p.is_file():
                return None
            examples.append((Image.open(p).convert("RGB"), cls))
    return examples


def _parse_class(text: str, classes: tuple[str, ...]) -> int:
    """Return the index of the matched class in *classes*, or ``-1``."""
    if not text:
        return -1
    answer = re.search(r"ANSWER:\s*(\w+)", text, flags=re.IGNORECASE)
    if answer:
        word = answer.group(1).upper()
        for i, cls in enumerate(classes):
            if word == cls.upper():
                return i
    # Fallback: last occurrence of any class keyword
    best_pos, best_idx = -1, -1
    for i, cls in enumerate(classes):
        for m in re.finditer(rf"\b{re.escape(cls)}\b", text, flags=re.IGNORECASE):
            if m.start() > best_pos:
                best_pos, best_idx = m.start(), i
    return best_idx


def label_multi_class(
    name: str,
    prompt: str,
    classes: tuple[str, ...],
    frame: pd.DataFrame | None = None,
    models: tuple[str, ...] = ("gpt54",),
    max_images: int = 0,
    examples: list[tuple[Image.Image, str]] | None = None,
    few_shot: bool | None = None,
) -> pd.DataFrame:
    """Label *name* with *N* ordinal classes and return merged model tables.

    ``classes`` defines both the answer vocabulary and the integer encoding:
    the first class maps to 0, the second to 1, etc.
    """
    for model in models:
        if model not in MODELS:
            raise ValueError(f"Unknown model {model!r}. Available: {sorted(MODELS)}")
    frame = load_cases() if frame is None else frame

    if few_shot is False:
        examples = None
    elif examples is None:
        examples = load_examples_multi(name, classes)
        if few_shot is True and examples is None:
            raise FileNotFoundError(
                f"Few-shot requested but examples/{name}_<class>.jpg not found"
            )
    n_shot = len(examples) if examples else 0
    print(f"[{name}] {n_shot}-shot prompting ({len(classes)} classes: {classes})")

    classes_str = " or ".join(classes)
    system = (
        "You label one non-pathological imaging artifact in a dermoscopy photograph. "
        "First give a one-sentence reason, then your answer. "
        f"Format: REASON: <one sentence> ANSWER: {classes_str}"
    )

    tables = [
        _label_model_multi(
            name, system, prompt, classes, frame, model, max_images, examples,
        )
        for model in models
    ]
    labeled = tables[0]
    for table in tables[1:]:
        labeled = labeled.merge(table, on="case_id", how="outer")
    return labeled


def _label_model_multi(
    name, system, prompt, classes, frame, model, max_images, examples,
) -> pd.DataFrame:
    """Write ``tmp/{name}_{model}.csv`` and return it."""
    column = f"{name}_{model}"
    out_path = TMP / f"{name}_{model}.csv"
    raw_path = TMP / f"{name}_{model}_raw.csv"
    done: set[str] = set()
    if out_path.is_file():
        saved = pd.read_csv(out_path)
        done = set(saved["case_id"].astype(str))
        print(f"[{name} {model}] resuming: {len(done)} already labeled")
    pending = [
        (str(row.case_id), row.path)
        for row in frame.itertuples(index=False)
        if str(row.case_id) not in done
    ]
    if max_images > 0:
        pending = pending[:max_images]
    print(
        f"[{name}] {len(pending)} images still needed for {model} -> {out_path.name}"
    )
    if not pending:
        return _read(out_path)

    client = MODELS[model][0]()
    batch: list[dict] = []
    raw_batch: list[dict] = []
    for case_id, path in tqdm(pending, desc=f"{name}:{model}"):
        try:
            image = Image.open(path).convert("RGB")
            image.thumbnail((512, 512))
        except Exception as exc:
            print(f"[SKIP] {case_id}: {exc}")
            continue
        try:
            text = MODELS[model][1](
                client, image, system, prompt, max_tokens=120, examples=examples,
            )
            vote = _parse_class(text, classes)
        except Exception as exc:
            text = f"ERROR: {exc}"
            vote = -1
            print(f"[ERR] {case_id} {model}: {exc}")
        image.close()
        batch.append({"case_id": case_id, column: vote})
        raw_batch.append({"case_id": case_id, "raw": text})
        if len(batch) >= 10:
            _append(out_path, raw_path, batch, raw_batch)
            batch, raw_batch = [], []
    if batch:
        _append(out_path, raw_path, batch, raw_batch)
    return _read(out_path)

