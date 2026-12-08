"""Ruler: a separate physical ruler or measuring tape placed beside the lesion.

NOT the dermoscope's built-in scale ticks or '3Gen/mm' markings — those are
part of the device and appear in almost every dermoscopy image.

4-shot: place ``ruler_yes1.jpg``, ``_yes2.jpg``, ``_no1.jpg``, ``_no2.jpg``
in ``examples/`` to upgrade from 0-shot.
"""

from __future__ import annotations

import pandas as pd

from edit_encoder.unlearn.label_spurious.vlm_label import label_yes_no

PROMPT = (
    "Is a separate physical ruler or measuring tape visible in this image? "
    "YES means you can see a white or colored plastic/paper ruler, measuring "
    "tape, or scale card placed next to the lesion by the clinician. It is a "
    "distinct object lying on or beside the skin, with printed numbers and ticks. "
    "NO if the only markings are the dermoscope's built-in scale (small ticks, "
    "'3Gen', 'mm', or fine grid lines imprinted on the dermoscope lens or housing). "
    "Those built-in dermoscope markings appear in almost every image and are NOT "
    "a physical ruler."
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
