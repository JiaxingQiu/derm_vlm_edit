"""Ruler markings: physical ruler, scale bar, or measurement ticks visible in the image.

2-shot: place ``ruler_yes1.jpg``, ``_yes2.jpg``, ``_no1.jpg``, ``_no2.jpg``
in ``examples/`` to upgrade from 0-shot.
"""

from __future__ import annotations

import pandas as pd

from edit_encoder.unlearn.label_spurious.vlm_label import label_yes_no

PROMPT = (
    "Are ruler markings or measurement tick marks visible in this dermoscopy image? "
    "YES means you can see regularly spaced lines or numbers printed on a ruler "
    "or scale bar, often labeled 'mm' or '3Gen'. "
    "NO if the image only has the dermoscope border, hair strands, or image edges. "
    "Skin texture lines and wrinkles are NOT ruler markings."
)


def scores(
    frame: pd.DataFrame | None = None,
    models: tuple[str, ...] = ("gpt54",),
    max_images: int = 0,
    overwrite: bool = False,
    few_shot: bool | None = None,
) -> pd.DataFrame:
    return label_yes_no(
        "ruler", PROMPT, frame=frame, models=models,
        max_images=max_images, overwrite=overwrite, few_shot=few_shot,
    )
