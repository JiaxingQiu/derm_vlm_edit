"""Fixed configuration for the ground-truth edit experiment.

One retrieval setup, so the p sweep and the bootstrap stay the only axes.
Existing human-edit jobs keep their own result folders.
"""

from __future__ import annotations

from pathlib import Path

RETRIEVAL_IMAGE = "dscope"
IMAGE_ENCODER = "panderm"
SCALER_DATASET = "dscope"
LANG_SCALER = 1.0
EMBED_MODE = "standalone_dual"
REJECT_THRESHOLD = 10
TEXT_ENCODER = "sbert"
IMAGE_POOL = "cls"

P_GRID = (10, 25, 50, 75, 90)
N_DRAWS = 3
BASE_SEED = 42
USER = "gt"
MODELS = ("medgemma", "dermatollama")
TAG = f"{IMAGE_ENCODER}_{SCALER_DATASET}_{RETRIEVAL_IMAGE}"

GT_ROOT = Path(__file__).resolve().parent
EDITING_ROOT = GT_ROOT.parent
DERM_EDIT_ROOT = EDITING_ROOT.parent


def tag_for(scaler_dataset: str | None = None) -> str:
    sd = scaler_dataset or SCALER_DATASET
    return f"{IMAGE_ENCODER}_{sd}_{RETRIEVAL_IMAGE}"


def results_base(scaler_dataset: str | None = None) -> Path:
    return DERM_EDIT_ROOT / "results" / "gt_edit" / tag_for(scaler_dataset)


def draw_dir(model_short: str, p: int, draw: int, scaler_dataset: str | None = None) -> Path:
    return results_base(scaler_dataset) / model_short / f"p{int(p)}" / f"b{int(draw):02d}"
