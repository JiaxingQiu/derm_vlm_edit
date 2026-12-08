"""Diagnosis-supervised losses for learn_y.

All losses share the same interface:

    objective = make_objective(loss, dim, labels, temperature)
    loss_val  = objective(embeddings, label_list)

``embeddings`` is ``[B, D]``, ``label_list`` is ``list[str]`` of length B.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

LOSSES = ("infonce", "supcon")


def make_objective(
    loss: str, dim: int, labels: list[str], temperature: float = 0.07
) -> nn.Module:
    loss = loss.lower().strip()
    if loss == "infonce":
        return DiagnosisInfoNCE(dim, labels, temperature)
    if loss == "supcon":
        return SupConLoss(labels, temperature)
    raise ValueError(f"Unknown loss {loss!r}. Expected one of {LOSSES}")


class DiagnosisInfoNCE(nn.Module):
    """Pull image toward its diagnosis prototype, push away from others.

    Has learnable prototypes — these can absorb gradient.
    """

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


class SupConLoss(nn.Module):
    """Supervised contrastive loss (Khosla et al., NeurIPS 2020).

    No prototypes. Every same-diagnosis pair in the batch is a positive;
    every cross-diagnosis pair is a negative. The loss acts directly on
    the image geometry.
    """

    def __init__(self, labels: list[str], temperature: float = 0.07):
        super().__init__()
        if not labels:
            raise ValueError("need at least one diagnosis")
        self.labels = list(labels)
        self.index = {label: i for i, label in enumerate(self.labels)}
        self.temperature = float(temperature)

    def forward(self, features: torch.Tensor, labels: list[str]) -> torch.Tensor:
        device = features.device
        targets = torch.tensor(
            [self.index[str(label)] for label in labels],
            device=device,
            dtype=torch.long,
        )
        features = F.normalize(features.float(), dim=-1)
        B = features.shape[0]
        sim = features @ features.T / self.temperature           # [B, B]
        mask_pos = targets.unsqueeze(0) == targets.unsqueeze(1)  # [B, B]
        mask_self = torch.eye(B, dtype=torch.bool, device=device)
        mask_pos = mask_pos & ~mask_self                         # exclude self
        n_pos = mask_pos.float().sum(dim=1)                      # positives per anchor

        # for numerical stability
        logits_max = sim.detach().amax(dim=1, keepdim=True)
        logits = sim - logits_max

        # log-sum-exp over all negatives + positives (excluding self)
        exp_logits = logits.exp() * (~mask_self).float()
        log_sum_exp = exp_logits.sum(dim=1, keepdim=True).clamp(min=1e-9).log()

        # mean of log-prob over positives
        log_prob = logits - log_sum_exp
        mean_log_prob = (mask_pos.float() * log_prob).sum(dim=1) / n_pos.clamp(min=1)

        # anchors with no positive in the batch contribute 0
        has_pos = n_pos > 0
        loss = -(mean_log_prob * has_pos.float()).sum() / has_pos.float().sum().clamp(min=1)
        return loss
