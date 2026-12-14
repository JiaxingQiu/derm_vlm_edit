"""VLM few-shot lesion box, then the shared square crop."""

from __future__ import annotations

import pandas as pd

from edit_encoder.edit.unlearn.editors.image_editors._base import ImageEditor


class Editor(ImageEditor):
    mode = "vlm_crop"

    def detect(
        self,
        frame: pd.DataFrame,
        *,
        max_images: int = 0,
        overwrite: bool = False,
    ) -> pd.DataFrame:
        from edit_encoder.edit.unlearn.editors.image_editors.vlm_crop.detect import detect_frame

        return detect_frame(frame, max_images=max_images, overwrite=overwrite)
