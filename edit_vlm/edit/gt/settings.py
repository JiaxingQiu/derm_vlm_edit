"""Fixed configuration for the ground-truth edit experiment.

One retrieval setup, so the p sweep and the bootstrap stay the only axes.
Existing human-edit jobs keep their own result folders.
"""

from __future__ import annotations

import sys
from pathlib import Path

RETRIEVAL_IMAGE = "dscope"
# Same pretrained towers as edit_encoder.edit.combo.PRETRAINED.
IMAGE_ENCODERS = ("panderm", "monet", "dermfm", "dermfm-aligned", "biomedclip", "dinov2")
IMAGE_ENCODER = "dermfm"
SCALER_DATASET = "dscope"
# 0 is image-only: the text encoder is not loaded. 1 was the PanDerm dual baseline.
LANG_SCALER = 0.0
EMBED_MODE = "standalone_dual"
REJECT_THRESHOLD = 10
# fixed = percentile gate. auto = probe-calibrated percentile.
REJECT_MODES = ("fixed", "auto")
REJECT_MODE = "auto"
# 0 tunes the auto gate once, after the batch. 25 tunes it every 25 new edits.
TUNE_REJECT_EVERY = 25
# ymid samples p% inside each class. random is the unstratified draw.
SPLITS = ("ymid", "random")
SPLIT = "ymid"
# none = the raw retrieval image. The other two are lesion detectors.
CROPS = ("none", "yolo_lesion", "malvil")
CROP = "yolo_lesion"
TEXT_ENCODER = "sbert"
IMAGE_POOL = "cls"

P_GRID = (10, 25, 50, 75, 90)
# One draw is the run. Pass --n-draws to bootstrap more.
N_DRAWS = 1
BASE_SEED = 42
USER = "gt"
MODELS = ("medgemma", "dermatollama")

GT_ROOT = Path(__file__).resolve().parent          # edit_vlm/edit/gt/
EDITING_ROOT = GT_ROOT.parent                      # edit_vlm/edit/
DERM_EDIT_ROOT = EDITING_ROOT.parent.parent        # derm_vlm_edit/

_shared = str(EDITING_ROOT / "shared")
if _shared not in sys.path:
    sys.path.insert(0, _shared)

import config as C  # noqa: E402


def grain_suffix(norm_answer: str | None = None) -> str:
    """Folder token for the scoring grain. ``y16`` keeps the historical names."""
    grain = (norm_answer or C.NORM_ANSWER).strip()
    if grain == "y16":
        return ""
    if grain == "y_mid":
        return "_ymid"
    return f"_{grain}"


def tag_for(
    scaler_dataset: str | None = None,
    image_encoder: str | None = None,
    crop: str | None = None,
    reject_mode: str | None = None,
    lang_scaler: float | None = None,
    tune_reject_every: int | None = None,
) -> str:
    """Result folder. Suffixes are absolute, so the old PanDerm paths stay put.

    ``_img`` is lang_scaler 0 and a crop token is the detector. ``_auto`` is
    the one-shot probe gate. ``_auto25`` retunes that gate every 25 edits.
    The current defaults land in
    ``dermfm_dscope_dscope_ymid_img_yolo_lesion_auto25``.
    """
    sd = scaler_dataset or SCALER_DATASET
    enc = image_encoder or IMAGE_ENCODER
    tag = f"{enc}_{sd}_{RETRIEVAL_IMAGE}{grain_suffix()}"
    scaler = LANG_SCALER if lang_scaler is None else float(lang_scaler)
    if scaler == 0.0:
        tag += "_img"
    chosen_crop = CROP if crop is None else crop
    if chosen_crop != "none":
        tag += f"_{chosen_crop}"
    chosen_gate = REJECT_MODE if reject_mode is None else reject_mode
    every = TUNE_REJECT_EVERY if tune_reject_every is None else int(tune_reject_every)
    if chosen_gate == "auto" and every <= 0:
        tag += "_auto"
    elif chosen_gate == "auto":
        tag += f"_auto{every}"
    elif chosen_gate != "fixed":
        tag += f"_{chosen_gate}"
    return tag


TAG = tag_for()


def results_base(
    scaler_dataset: str | None = None,
    image_encoder: str | None = None,
    crop: str | None = None,
    reject_mode: str | None = None,
    lang_scaler: float | None = None,
    tune_reject_every: int | None = None,
) -> Path:
    return DERM_EDIT_ROOT / "results" / "gt_edit" / tag_for(
        scaler_dataset, image_encoder, crop, reject_mode, lang_scaler, tune_reject_every,
    )


def draw_dir(
    model_short: str,
    p: int,
    draw: int,
    scaler_dataset: str | None = None,
    image_encoder: str | None = None,
    crop: str | None = None,
    reject_mode: str | None = None,
    lang_scaler: float | None = None,
    tune_reject_every: int | None = None,
) -> Path:
    return results_base(
        scaler_dataset, image_encoder, crop, reject_mode, lang_scaler, tune_reject_every,
    ) / model_short / f"p{int(p)}" / f"b{int(draw):02d}"
