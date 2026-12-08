"""Purple ink markings. A hue threshold confuses these with blue-white veil, so a VLM answers yes or no."""

from __future__ import annotations

import pandas as pd

from edit_encoder.unlearn.label_spurious.vlm_label import label_yes_no

PROMPT = (
    "Are purple ink markings visible in this dermoscopy image? "
    "Count purple or violet surgical-ink dots, pen crosses, and scribbles. "
    "Do not count lesion pigment, blood, vessels, or blue-white veil. "
    "Answer YES or NO only."
)


def scores(
    frame: pd.DataFrame | None = None,
    models: tuple[str, ...] = ("gpt54", "opus48"),
    max_images: int = 0,
    overwrite: bool = False,
) -> pd.DataFrame:
    return label_yes_no(
        "purple_ink",
        PROMPT,
        frame=frame,
        models=models,
        max_images=max_images,
        overwrite=overwrite,
    )
