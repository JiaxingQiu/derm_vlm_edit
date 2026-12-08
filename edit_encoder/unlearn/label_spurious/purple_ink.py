"""Purple ink markings: surgical pen dots, crosses, or scribbles.

2-shot: place ``purple_ink_yes1.jpg``, ``_yes2.jpg``, ``_no1.jpg``,
``_no2.jpg`` in ``examples/`` to upgrade from 0-shot.
"""

from __future__ import annotations

import pandas as pd

from edit_encoder.unlearn.label_spurious.vlm_label import label_yes_no

PROMPT = (
    "Are purple or violet surgical ink markings visible on the skin in this image? "
    "YES means you can see ink dots, pen crosses, or scribbles in purple, violet, "
    "or blue-black that were drawn by a clinician. The ink sits ON the skin surface. "
    "NO if the dark marks are hair strands, blood spots, dark lesion pigment, "
    "vessels, blue-white veil, or ruler markings. "
    "Hair is thin and elongated — ink marks are blotchy or geometric."
)


def scores(
    frame: pd.DataFrame | None = None,
    models: tuple[str, ...] = ("gpt54",),
    max_images: int = 0,
    overwrite: bool = False,
    few_shot: bool | None = None,
) -> pd.DataFrame:
    return label_yes_no(
        "purple_ink", PROMPT, frame=frame, models=models,
        max_images=max_images, overwrite=overwrite, few_shot=few_shot,
    )
