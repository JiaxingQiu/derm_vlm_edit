"""Baseline: always crop the center quarter of the thumbnail."""

from __future__ import annotations

import pandas as pd

from edit_encoder.edit.unlearn.editors.image_editors._base import ImageEditor


class Editor(ImageEditor):
    mode = "center"

    def detect(
        self,
        frame: pd.DataFrame,
        *,
        max_images: int = 0,
        overwrite: bool = False,
    ) -> pd.DataFrame:
        from edit_encoder.edit.unlearn.editors.image_editors.center.detect import detect_frame

        return detect_frame(frame, max_images=max_images)
