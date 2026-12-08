"""Body position: does the image show a recognizable anatomical location?

0-shot by default. Place ``body_position_yes1.jpg``, ``_yes2.jpg``,
``_no1.jpg``, ``_no2.jpg`` in ``examples/`` to upgrade to 4-shot.
"""

from __future__ import annotations

import pandas as pd

from edit_encoder.unlearn.label_spurious.vlm_label import label_yes_no

PROMPT = (
    "Can you tell the anatomical body site from visual cues in this dermoscopy image? "
    "YES means structural landmarks are visible that reveal the location: a nail plate, "
    "finger shape, ear cartilage, lip mucosa, scalp hair follicles, sole ridge pattern, etc. "
    "NO if the image shows only generic flat skin with a lesion and no identifiable landmarks. "
    "Do not guess the site from the lesion type or skin color."
)


def scores(
    frame: pd.DataFrame | None = None,
    models: tuple[str, ...] = ("gpt54",),
    max_images: int = 0,
    overwrite: bool = False,
    few_shot: bool | None = None,
) -> pd.DataFrame:
    return label_yes_no(
        "body_position", PROMPT, frame=frame, models=models,
        max_images=max_images, overwrite=overwrite, few_shot=few_shot,
    )
