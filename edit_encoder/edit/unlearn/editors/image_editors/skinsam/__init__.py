"""SAM ViT-B whose mask decoder was fine-tuned on ISIC and PH2."""

from __future__ import annotations

import pandas as pd

from edit_encoder.edit.unlearn.editors.image_editors._base import ImageEditor

HUB = "ahishamm/skinsam"


class Editor(ImageEditor):
    mode = "skinsam"

    def detect(
        self,
        frame: pd.DataFrame,
        *,
        max_images: int = 0,
        overwrite: bool = False,
    ) -> pd.DataFrame:
        from edit_encoder.edit.unlearn.editors.image_editors.sam.detect import detect_frame

        return detect_frame(
            frame, hub=HUB, tag=self.mode, max_images=max_images, overwrite=overwrite,
        )
