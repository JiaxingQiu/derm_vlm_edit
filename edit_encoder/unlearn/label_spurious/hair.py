"""Hair: visible hair strands overlying the lesion or field.

0-shot by default. Place ``hair_yes1.jpg``, ``_yes2.jpg``, ``_no1.jpg``,
``_no2.jpg`` in ``examples/`` to upgrade to 4-shot.
"""

from __future__ import annotations

import pandas as pd

from edit_encoder.unlearn.label_spurious.vlm_label import label_yes_no

PROMPT = (
    "Are hair strands visible in this dermoscopy image? "
    "YES means you can see one or more thin, elongated strands (dark or light) "
    "crossing the skin or the lesion. Hairs are typically curved or straight lines "
    "much thinner than the lesion. "
    "NO if the dark lines are blood vessels, skin folds, ruler ticks, or ink marks."
)


def scores(
    frame: pd.DataFrame | None = None,
    models: tuple[str, ...] = ("gpt54",),
    max_images: int = 0,
    overwrite: bool = False,
    few_shot: bool | None = None,
) -> pd.DataFrame:
    return label_yes_no(
        "hair", PROMPT, frame=frame, models=models,
        max_images=max_images, overwrite=overwrite, few_shot=few_shot,
    )
