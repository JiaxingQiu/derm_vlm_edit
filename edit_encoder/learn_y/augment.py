"""Balance minority diagnoses up to the largest training class.

``mixup`` blends a live embedding with a partner from a precomputed bank
(built once from the pretrained encoder). ``mixup_adapt`` rebuilds that
bank every epoch so partners track the evolving encoder. ``interp_pixel``
blends two training images in pixel space before encoding. The largest
class gets zero synthetics. A diagnosis with one image is skipped.
Validation does not use any augmentation.
"""

from __future__ import annotations

import random

import numpy as np
import torch
from PIL import Image

AUGS = ("mixup", "mixup_adapt", "interp_pixel")
BLEND_T = (0.3, 0.7)


def normalize(aug: str | None) -> str | None:
    if aug is None:
        return None
    key = str(aug).strip().lower()
    if not key:
        return None
    if key not in AUGS:
        raise ValueError(f"Unknown aug {aug!r}. Expected one of: {', '.join(AUGS)}")
    return key


def balance_summary(rows: list[dict], label_col: str = "y16") -> str:
    """How many synthetics each diagnosis receives."""
    counts: dict[str, int] = {}
    for row in rows:
        label = str(row[label_col])
        counts[label] = counts.get(label, 0) + 1
    top_label, top_n = max(counts.items(), key=lambda item: item[1])
    lines = []
    total = 0
    for label, count in sorted(counts.items(), key=lambda item: -item[1]):
        if count < 2:
            lines.append(f"  {label}  {count}  skip")
            continue
        extra = max(0, top_n - count)
        total += extra
        if extra:
            lines.append(f"  {label}  {count}  +{extra}")
    return "\n".join([f"target {top_n}  {top_label}  synthetics {total}", *lines])


class Balance:
    """Synthetic samples for one training pass.

    ``add_images`` runs before the encoder. ``add_embeddings`` runs after it.
    Each is a no-op for the other augmentation.
    """

    def __init__(self, aug: str, rows: list[dict], label_col: str = "y16"):
        self.aug = aug
        self.label_col = label_col
        self.by_label: dict[str, list[dict]] = {}
        self.slots: dict[str, list[int]] = {}
        self.quota: dict[str, int] = {}
        self.vectors: dict[str, torch.Tensor] = {}
        for index, row in enumerate(rows):
            label = str(row[label_col])
            self.by_label.setdefault(label, []).append(row)
            self.slots.setdefault(label, []).append(index)
        self.quota = _quota(self.by_label)

    def load_bank(self, encoder, rows: list[dict], chunk: int) -> None:
        """Encode the training set. Restores whichever modules were training."""
        from reasonedit.encoders.images import load_rgb

        from edit_encoder.unlearn.encoder import embed

        training = [module for module in encoder._model.modules() if module.training]
        encoder._model.eval()
        try:
            parts = []
            step = max(int(chunk), 1)
            for start in range(0, len(rows), step):
                batch = rows[start:start + step]
                images = [load_rgb(row["path"]) for row in batch]
                with torch.no_grad():
                    parts.append(embed(encoder, images, chunk=len(images)).detach())
                for image in images:
                    image.close()
        finally:
            for module in training:
                module.training = True
        encoded = torch.cat(parts, dim=0)
        for label, index in self.slots.items():
            self.vectors[label] = encoded[index]
        print(f"[learn_y] mixup bank {len(rows)}", flush=True)

    def add_images(self, images, labels, paths):
        if self.aug != "interp_pixel":
            return images, labels
        from reasonedit.encoders.images import load_rgb

        extra_images, extra_labels = [], []
        low, high = BLEND_T
        for image, label, path in zip(images, labels, paths):
            for _ in range(self.quota.get(str(path), 0)):
                partner = load_rgb(_partner(self.by_label[str(label)], path)["path"])
                try:
                    extra_images.append(_blend(image, partner, random.uniform(low, high)))
                finally:
                    partner.close()
                extra_labels.append(str(label))
        if not extra_images:
            return images, labels
        return list(images) + extra_images, list(labels) + extra_labels

    def add_embeddings(self, online: torch.Tensor, labels: list[str], paths: list[str]):
        if not self.vectors:
            return online, labels
        extra, extra_labels = [], []
        low, high = BLEND_T
        for index, (label, path) in enumerate(zip(labels, paths)):
            quota = self.quota.get(str(path), 0)
            if quota <= 0 or label not in self.vectors:
                continue
            group = self.by_label[label]
            slots = [slot for slot, row in enumerate(group) if str(row["path"]) != str(path)]
            if not slots:
                continue
            vectors = self.vectors[label]
            for _ in range(quota):
                partner = vectors[random.choice(slots)].to(dtype=online.dtype)
                weight = random.uniform(low, high)
                extra.append(weight * online[index] + (1.0 - weight) * partner)
                extra_labels.append(label)
        if not extra:
            return online, labels
        return torch.cat([online, torch.stack(extra)], dim=0), list(labels) + extra_labels


def setup(aug: str, rows: list[dict], label_col: str = "y16") -> Balance:
    """Build the balance plan once before the epoch loop."""
    return Balance(aug, rows, label_col)


def _quota(by_label: dict[str, list[dict]]) -> dict[str, int]:
    """Spread each class deficit across its own images. Sum per class equals the deficit."""
    largest = max(len(group) for group in by_label.values())
    quota = {}
    for group in by_label.values():
        paths = [str(row["path"]) for row in group]
        if len(paths) < 2:
            for path in paths:
                quota[path] = 0
            continue
        deficit = largest - len(paths)
        share, extra = divmod(max(deficit, 0), len(paths))
        order = list(paths)
        random.shuffle(order)
        for rank, path in enumerate(order):
            quota[path] = share + (1 if rank < extra else 0)
    return quota


def _partner(group: list[dict], path: str) -> dict:
    others = [row for row in group if str(row["path"]) != str(path)]
    return random.choice(others)


def _blend(anchor: Image.Image, partner: Image.Image, weight: float) -> Image.Image:
    if partner.size != anchor.size:
        partner = partner.resize(anchor.size, Image.BICUBIC)
    mixed = weight * np.asarray(anchor, np.float32) + (1.0 - weight) * np.asarray(partner, np.float32)
    return Image.fromarray(mixed.round().clip(0, 255).astype(np.uint8), "RGB")
