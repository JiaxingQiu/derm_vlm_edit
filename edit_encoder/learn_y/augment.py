"""Training-only, same-diagnosis augmentations for learn_y.

``None`` leaves each batch as it is. Two names are available:

* ``mixup`` — blend two same-diagnosis embeddings from the current batch.
* ``interp_pixel`` — blend two same-diagnosis training images, then encode
  the result. The partner image is drawn from the full training set.

Validation does not call these. Hyperparameters live here so the trainers
only pass the augmentation name.
"""

from __future__ import annotations

import random

import numpy as np
import torch
from PIL import Image

AUGS = ("mixup", "interp_pixel")

MIXUP_ALPHA = 0.4
INTERP_T = (0.3, 0.7)


def normalize(aug: str | None) -> str | None:
    """Return a known augmentation name, or None."""
    if aug is None:
        return None
    key = str(aug).strip().lower()
    if not key:
        return None
    if key not in AUGS:
        known = ", ".join(AUGS)
        raise ValueError(f"Unknown aug {aug!r}. Expected one of: {known}")
    return key


def partners_for(aug: str | None, rows: list[dict]) -> dict[str, list[dict]] | None:
    """Training rows grouped by diagnosis. Only ``interp_pixel`` needs this."""
    if aug != "interp_pixel":
        return None
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(str(row["y16"]), []).append(row)
    return grouped


def expand_images(aug, images, labels, paths, partners):
    """Append one pixel blend per image that has a different same-diagnosis partner."""
    if aug != "interp_pixel":
        return images, labels
    if partners is None:
        raise RuntimeError("interp_pixel needs the training rows indexed by diagnosis")
    from reasonedit.encoders.images import load_rgb

    extra_images = []
    extra_labels = []
    low, high = INTERP_T
    for image, label, path in zip(images, labels, paths):
        choices = [row for row in partners.get(str(label), []) if str(row["path"]) != str(path)]
        if not choices:
            continue
        partner = load_rgb(random.choice(choices)["path"])
        try:
            blended = _blend(image, partner, random.uniform(low, high))
        finally:
            partner.close()
        extra_images.append(blended)
        extra_labels.append(str(label))
    if not extra_images:
        return images, labels
    return list(images) + extra_images, list(labels) + extra_labels


def expand_embeddings(aug, embeddings: torch.Tensor, labels: list[str]):
    """Append one same-diagnosis mixup embedding per anchor that has a partner."""
    if aug != "mixup":
        return embeddings, labels
    groups: dict[str, list[int]] = {}
    for index, label in enumerate(labels):
        groups.setdefault(str(label), []).append(index)
    mixed = []
    mixed_labels = []
    for index, label in enumerate(labels):
        others = [other for other in groups[str(label)] if other != index]
        if not others:
            continue
        partner = random.choice(others)
        mix = float(np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA))
        mixed.append(mix * embeddings[index] + (1.0 - mix) * embeddings[partner])
        mixed_labels.append(str(label))
    if not mixed:
        return embeddings, labels
    extra = torch.stack(mixed, dim=0)
    return torch.cat([embeddings, extra], dim=0), list(labels) + mixed_labels


def _blend(anchor: Image.Image, partner: Image.Image, weight: float) -> Image.Image:
    """``weight`` is the share kept from ``anchor``."""
    if partner.size != anchor.size:
        partner = partner.resize(anchor.size, Image.BICUBIC)
    left = np.asarray(anchor, dtype=np.float32)
    right = np.asarray(partner, dtype=np.float32)
    mixed = weight * left + (1.0 - weight) * right
    return Image.fromarray(mixed.round().clip(0, 255).astype(np.uint8), "RGB")
