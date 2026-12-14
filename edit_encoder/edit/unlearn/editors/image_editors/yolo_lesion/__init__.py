"""YOLO26s-seg fine-tuned on ISIC 2018 — direct lesion box."""

from __future__ import annotations

import pandas as pd

from edit_encoder.edit.unlearn.editors.image_editors._base import ImageEditor


class Editor(ImageEditor):
    mode = "yolo_lesion"

    def detect(
        self,
        frame: pd.DataFrame,
        *,
        max_images: int = 0,
        overwrite: bool = False,
    ) -> pd.DataFrame:
        from edit_encoder.edit.unlearn.editors.image_editors.yolo_lesion.detect import detect_frame

        return detect_frame(frame, max_images=max_images)
