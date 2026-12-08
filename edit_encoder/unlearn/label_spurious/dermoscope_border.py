"""Dermoscope border: the dark physical rim of the dermoscope visible at the edge of the circular field.

This is NOT the black background padding — it is the metallic or plastic ring
of the device itself, visible as a dark band just inside or at the boundary
of the illuminated skin area.

2-shot: place ``dermoscope_border_yes1.jpg``, ``_yes2.jpg``, ``_no1.jpg``,
``_no2.jpg`` in ``examples/`` to upgrade from 0-shot.
"""

from __future__ import annotations

import pandas as pd

from edit_encoder.unlearn.label_spurious.vlm_label import label_yes_no

PROMPT = (
    "Is a sharp physical rim or housing of the dermoscope device visible? "
    "YES means you can see the actual metallic or plastic edge of the device "
    "as a distinct ring or arc with a hard boundary. "
    "NO if the image only has gradual optical vignetting (soft darkening toward "
    "the edges), or only black background padding outside the circular field. "
    "Vignetting alone is NOT the dermoscope border."
)


def scores(
    frame: pd.DataFrame | None = None,
    models: tuple[str, ...] = ("gpt54",),
    max_images: int = 0,
    overwrite: bool = False,
    few_shot: bool | None = None,
) -> pd.DataFrame:
    return label_yes_no(
        "dermoscope_border", PROMPT, frame=frame, models=models,
        max_images=max_images, overwrite=overwrite, few_shot=few_shot,
    )
