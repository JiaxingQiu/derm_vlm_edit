"""InfoNCE with the diagnosis as the other modality.

Each y16 label has one learnable prototype. An image is pulled toward its
diagnosis and pushed away from the others. The prototypes are training-only;
the saved edit is the image LoRA.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiagnosisInfoNCE(nn.Module):
    def __init__(self, dim: int, labels: list[str], temperature: float = 0.07):
        super().__init__()
        if not labels:
            raise ValueError("need at least one diagnosis")
        self.labels = list(labels)
        self.index = {label: i for i, label in enumerate(self.labels)}
        self.temperature = float(temperature)
        self.prototypes = nn.Embedding(len(self.labels), dim)
        nn.init.normal_(self.prototypes.weight, std=0.02)

    def forward(self, image: torch.Tensor, labels: list[str]) -> torch.Tensor:
        target = torch.tensor(
            [self.index[str(label)] for label in labels],
            device=image.device,
            dtype=torch.long,
        )
        image = F.normalize(image.float(), dim=-1)
        proto = F.normalize(self.prototypes.weight.float(), dim=-1)
        logits = image @ proto.T / self.temperature
        return F.cross_entropy(logits, target)
