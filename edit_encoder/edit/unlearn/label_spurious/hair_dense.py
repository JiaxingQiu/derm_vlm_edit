"""Hair density: 3-level VLM classification (NONE / PERIPHERAL / OVERLAY).

Replaces the pixel-based DullRazor score with a vision-language model that
distinguishes three levels of hair artifact:

    OVERLAY (2)    — dense hair directly on the lesion, obstructing the view
    PERIPHERAL (1) — hair visible but not covering the lesion
    NONE (0)       — no significant hair

The six few-shot examples are loaded from the case table at runtime — no
saved JPEG files needed.  Edit ``EXAMPLES`` below to reassign labels.
"""

from __future__ import annotations

import pandas as pd
from PIL import Image

from edit_encoder.edit.unlearn.label_spurious.vlm_label import label_multi_class

CLASSES = ("NONE", "PERIPHERAL", "OVERLAY")

PROMPT = (
    "Classify the hair visible in this dermoscopy image into one of three levels:\n"
    "OVERLAY — Dense hair strands directly overlay the lesion, significantly "
    "obstructing the view of the underlying skin or lesion structure.\n"
    "PERIPHERAL — Hair is visible in the image but does NOT significantly "
    "cover the central lesion area. The lesion itself is mostly clear.\n"
    "NONE — No hair, or hair that is sparse and not dense. A few thin "
    "scattered strands do not count as dense hair."
)

# ---- few-shot examples: case_id -> class label ----
# 2 per class.  Reassign after visual inspection.
EXAMPLES = {
    "573_dscope":  "OVERLAY",
    "1078_dscope": "OVERLAY",
    "799_dscope":  "PERIPHERAL",
    "4_dscope":    "PERIPHERAL",
    "77_dscope":   "NONE",
    "248_dscope":  "NONE",
}


# ------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------

def _path_map(frame: pd.DataFrame) -> dict[str, str]:
    f = frame.copy()
    f["case_id"] = f["case_id"].astype(str)
    return dict(zip(f["case_id"], f["path"]))


def build_examples(frame: pd.DataFrame) -> list[tuple[Image.Image, str]]:
    """Return ``[(image, class_label), ...]`` for the IDs in ``EXAMPLES``."""
    paths = _path_map(frame)
    result: list[tuple[Image.Image, str]] = []
    for case_id, label in EXAMPLES.items():
        if case_id not in paths:
            print(f"[warn] example {case_id} not in frame — skipping")
            continue
        img = Image.open(paths[case_id]).convert("RGB")
        img.thumbnail((512, 512))
        result.append((img, label))
    return result


def pilot(
    frame: pd.DataFrame,
    model: str = "gpt54",
    n_query: int = 2,
) -> pd.DataFrame:
    """Show examples, label *n_query* images with *model*, print raw answers.

    Returns the small result table.  Writes only
    ``tmp/hair_dense_{model}.csv`` and ``tmp/hair_dense_{model}_raw.csv``.
    """
    import matplotlib.pyplot as plt

    from edit_encoder.edit.unlearn.label_spurious.io import TMP

    frame = frame.copy()
    frame["case_id"] = frame["case_id"].astype(str)

    # ---- show prompt ----
    print(PROMPT)
    print()

    # ---- build & show examples ----
    examples = build_examples(frame)
    n = len(examples)
    print(f"{n} few-shot examples ({', '.join(f'{l}: {sum(1 for _,ll in examples if ll==l)}' for l in CLASSES)})")
    if examples:
        fig, axes = plt.subplots(1, n, figsize=(2.3 * n, 3))
        if n == 1:
            axes = [axes]
        ids = list(EXAMPLES.keys())
        for i, (ax, (img, label)) in enumerate(zip(axes, examples)):
            ax.imshow(img)
            ax.set_title(f"{label}\n{ids[i]}", fontsize=8)
            ax.axis("off")
        fig.suptitle("few-shot examples", fontsize=11)
        fig.tight_layout()
        plt.show()

    # ---- pick query images (exclude examples) ----
    example_ids = set(EXAMPLES.keys())
    queries = (
        frame[~frame["case_id"].isin(example_ids)]
        .head(n_query)
        .reset_index(drop=True)
    )
    print(f"\n{len(queries)} query images → {model}:")
    fig, axes = plt.subplots(1, len(queries), figsize=(4 * len(queries), 4))
    if len(queries) == 1:
        axes = [axes]
    for ax, row in zip(axes, queries.itertuples(index=False)):
        ax.imshow(Image.open(row.path).convert("RGB"))
        ax.set_title(row.case_id, fontsize=9)
        ax.axis("off")
    fig.suptitle("queries", fontsize=11)
    fig.tight_layout()
    plt.show()

    # ---- clean previous checkpoint ----
    for p in TMP.glob("hair_dense_*"):
        p.unlink()
        print(f"[redo] deleted {p.name}")

    # ---- call the model ----
    result = scores(queries, models=(model,), examples=examples)

    # ---- print raw reasoning ----
    raw_path = TMP / f"hair_dense_{model}_raw.csv"
    if raw_path.is_file():
        print("\n--- raw GPT responses ---")
        print(raw_path.read_text())

    return result


# ------------------------------------------------------------------
# full-dataset entry point (same interface as other artifacts)
# ------------------------------------------------------------------

def scores(
    frame: pd.DataFrame | None = None,
    models: tuple[str, ...] = ("gpt54",),
    max_images: int = 0,
    few_shot: bool | None = None,
    examples: list[tuple[Image.Image, str]] | None = None,
) -> pd.DataFrame:
    return label_multi_class(
        "hair_dense", PROMPT, CLASSES,
        frame=frame, models=models, max_images=max_images,
        few_shot=few_shot, examples=examples,
    )
