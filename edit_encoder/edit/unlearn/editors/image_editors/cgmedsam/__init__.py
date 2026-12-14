"""CG-MedSAM: contrast-gated MedSAM fine-tuned on ISIC 2018 + sDDI."""

from __future__ import annotations

import pandas as pd

from edit_encoder.edit.unlearn.editors.image_editors._base import ImageEditor


class Editor(ImageEditor):
    mode = "cgmedsam"

    def detect(
        self,
        frame: pd.DataFrame,
        *,
        max_images: int = 0,
        overwrite: bool = False,
    ) -> pd.DataFrame:
        from edit_encoder.edit.unlearn.editors.image_editors.cgmedsam.detect import detect_frame

        return detect_frame(frame, max_images=max_images, overwrite=overwrite)
