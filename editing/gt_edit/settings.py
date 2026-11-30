"""Fixed configuration for the ground-truth edit experiment.

One retrieval setup, so the p sweep and the bootstrap stay the only axes.
Existing human-edit jobs keep their own result folders.
"""

from __future__ import annotations

from pathlib import Path

RETRIEVAL_IMAGE = "dscope"
IMAGE_ENCODER = "panderm"
SCALER_DATASET = "derm"
EMBED_MODE = "standalone_dual"
REJECT_THRESHOLD = 10
TEXT_ENCODER = "sbert"
IMAGE_POOL = "cls"

P_GRID = (10, 25, 50, 75, 90)
N_DRAWS = 3
BASE_SEED = 42
USER = "gt"
MODELS = ("medgemma", "dermatollama")
TAG = "panderm_derm_dscope"

GT_ROOT = Path(__file__).resolve().parent
EDITING_ROOT = GT_ROOT.parent
DERM_EDIT_ROOT = EDITING_ROOT.parent


def results_base() -> Path:
    return DERM_EDIT_ROOT / "results" / "gt_edit" / TAG


def draw_dir(model_short: str, p: int, draw: int) -> Path:
    return results_base() / model_short / f"p{int(p)}" / f"b{int(draw):02d}"
