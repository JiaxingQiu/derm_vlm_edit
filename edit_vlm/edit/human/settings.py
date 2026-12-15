"""Shared configuration for human-feedback edit experiments.

Parallels ``edit/gt/settings.py`` but adds annotator-level axes.
Retrieval and encoder knobs default to the same values as the GT pipeline
so the two case studies are directly comparable.
"""

from __future__ import annotations

import sys
from pathlib import Path

HUMAN_ROOT = Path(__file__).resolve().parent       # edit_vlm/edit/human/
EDITING_ROOT = HUMAN_ROOT.parent                   # edit_vlm/edit/
DERM_EDIT_ROOT = EDITING_ROOT.parent.parent        # derm_vlm_edit/

_shared = str(EDITING_ROOT / "shared")
if _shared not in sys.path:
    sys.path.insert(0, _shared)

import config as C  # noqa: E402

# ── Annotators ───────────────────────────────────────────────────────────
# The 5 included annotators (see data/include_users.json).
ANNOTATORS = [
    "achiou@stanford.edu",          # Albert Chiou
    "cvasavda@bwh.harvard.edu",     # Chirag Vasavda
    "jesse.y.liu.md@gmail.com",     # Jesse Liu
    "lhunterellul",                 # Lindsey Hunter-Ellul
    "wmurphy13@gmail.com",          # William Murphy
]
DEFAULT_ANNOTATOR = "jesse.y.liu.md@gmail.com"

# Display names for the viz (login_id → short first name).
ANNOTATOR_NAMES = {
    "achiou@stanford.edu": "Albert",
    "cvasavda@bwh.harvard.edu": "Chirag",
    "jesse.y.liu.md@gmail.com": "Jesse",
    "lhunterellul": "Lindsey",
    "wmurphy13@gmail.com": "William",
}
ANNOTATOR_FROM_NAME = {v: k for k, v in ANNOTATOR_NAMES.items()}

# ── VLMs ─────────────────────────────────────────────────────────────────
MODELS = ("medgemma", "dermatollama", "gpt53")

# ── Label resolution ─────────────────────────────────────────────────────
# Which normalization grain to use for defining errors and scoring.
# y16 = 16-class MIDAS, y_mid = 6-class (Melanoma separate from benign melanocytic), y3 = malignant/benign/other
LABEL_RESOLUTIONS = ("y16", "y_mid", "y3")
DEFAULT_LABEL_RESOLUTION = "y_mid"

# ── Split strategies ─────────────────────────────────────────────────────
SPLIT_STRATEGIES = ("stratified", "longitudinal")
DEFAULT_SPLIT = "stratified"

# ── Retrieval / encoder defaults (same as GT for comparability) ──────────
RETRIEVAL_IMAGE = "dscope"
IMAGE_ENCODER = "dermfm"
SCALER_DATASET = "dscope"
LANG_SCALER = 0.0
EMBED_MODE = "standalone_dual"
REJECT_THRESHOLD = 10
REJECT_MODE = "auto"
TUNE_REJECT_EVERY = 25
CROP = "yolo_lesion"
TEXT_ENCODER = "sbert"
IMAGE_POOL = "cls"

# ── Bootstrap ────────────────────────────────────────────────────────────
P_GRID = (10, 25, 50, 75, 90)
N_DRAWS = 1
BASE_SEED = 42


def grain_suffix(label_resolution: str | None = None) -> str:
    grain = (label_resolution or DEFAULT_LABEL_RESOLUTION).strip()
    if grain == "y16":
        return ""
    if grain == "y_mid":
        return "_ymid"
    return f"_{grain}"


def results_base(
    scope: str = "intra",
    label_resolution: str | None = None,
) -> Path:
    """``results/human_edit/{scope}/``."""
    return DERM_EDIT_ROOT / "results" / "human_edit" / scope


def draw_dir(
    scope: str,
    annotator: str,
    model_short: str,
    p: int,
    draw: int,
    split: str = "longitudinal",
    label_resolution: str | None = None,
) -> Path:
    """``results/human_edit/{scope}/{annotator}/{split}_{resolution}/{model}/p{p}/b{draw}``."""
    grain = (label_resolution or DEFAULT_LABEL_RESOLUTION).strip()
    safe_user = annotator.replace("@", "_at_").replace(".", "_")
    return (
        results_base(scope, label_resolution)
        / safe_user
        / f"{split}_{grain}"
        / model_short
        / f"p{int(p)}"
        / f"b{int(draw):02d}"
    )
