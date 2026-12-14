"""Unsupervised PanDerm patch-energy boxes.

This is patch energy, not a trained head, because concept masks are not in
the repo. Nothing here is a decoder, and diagnosis labels are not read.
The box is the high-energy region of frozen ViT-L/16 patch tokens.
"""

from __future__ import annotations

import pandas as pd

from edit_encoder.edit.unlearn.editors.image_editors._base import ImageEditor


class Editor(ImageEditor):
    """Lesion box from PanDerm patch energy, then the shared square crop."""

    mode = "panderm_seg"

    def detect(
        self,
        frame: pd.DataFrame,
        *,
        max_images: int = 0,
        overwrite: bool = False,
    ) -> pd.DataFrame:
        """Box rows of ``frame`` (``case_id``, ``path``).

        ``x, y, w, h`` are integer pixels on a thumbnail whose long side is at
        most 512. Cached ids in ``tmp/boxes.csv`` are skipped unless
        ``overwrite`` is true. ``raw`` is ``unsupervised_patch_energy``.
        """
        from edit_encoder.edit.unlearn.editors.image_editors.panderm_seg.detect import detect_frame

        return detect_frame(frame, max_images=max_images, overwrite=overwrite)
