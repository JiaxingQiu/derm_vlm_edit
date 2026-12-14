"""I-JEPA, DINO, and BYOL on a stack of views of one image.

Each objective maps ``(online [V, D], target [V, D])`` to a scalar. ``target``
is the stop-gradient side. View 0 is the original image; the rest are altered
views. Heads used here are training-only and are not part of the saved adapter.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


_ALIASES = {
    "jepa": "jepa",
    "ijepa": "jepa",
    "i-jepa": "jepa",
    "dino": "dino",
    "byol": "byol",
}


def canonical_objective(name: str) -> str:
    key = name.lower().strip()
    if key not in _ALIASES:
        known = "jepa (i-jepa), dino, byol"
        raise ValueError(f"Unknown objective {name!r}. Expected one of: {known}")
    return _ALIASES[key]


def get_objective(name: str, dim: int) -> "Objective":
    key = canonical_objective(name)
    if key == "jepa":
        return JEPA(dim)
    if key == "dino":
        return DINO(dim)
    return BYOL(dim)


class Objective(nn.Module):
    def update_target(self, decay: float) -> None:
        """EMA of any teacher head. The backbone EMA lives with the LoRA."""

    def forward(self, online: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def _predictor(dim: int) -> nn.Sequential:
    hidden = max(dim // 4, 64)
    return nn.Sequential(
        nn.Linear(dim, hidden),
        nn.GELU(),
        nn.Linear(hidden, dim),
    )


def _unit(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.float(), dim=-1)


class JEPA(Objective):
    """Predict each altered view from the original image, in embedding space."""

    def __init__(self, dim: int):
        super().__init__()
        self.predictor = _predictor(dim)

    def forward(self, online: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if target.shape[0] < 2:
            raise ValueError("I-JEPA needs the original image and at least one altered view")
        predicted = _unit(self.predictor(online[:1]))
        observed = _unit(target[1:])
        return F.mse_loss(predicted.expand_as(observed), observed)


class BYOL(Objective):
    """Online predictor matches the EMA embedding of every other view."""

    def __init__(self, dim: int):
        super().__init__()
        self.predictor = _predictor(dim)

    def forward(self, online: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        predicted = _unit(self.predictor(online))
        observed = _unit(target)
        cosine = predicted @ observed.T
        mask = ~torch.eye(cosine.shape[0], dtype=torch.bool, device=cosine.device)
        return (2 - 2 * cosine[mask]).mean()


class DINO(Objective):
    """Self-distillation with a centering teacher and a sharpened student."""

    def __init__(
        self,
        dim: int,
        prototypes: int = 256,
        student_temp: float = 0.1,
        teacher_temp: float = 0.04,
        center_momentum: float = 0.9,
    ):
        super().__init__()
        self.student_temp = student_temp
        self.teacher_temp = teacher_temp
        self.center_momentum = center_momentum
        self.student = nn.Linear(dim, prototypes)
        self.teacher = nn.Linear(dim, prototypes)
        self.teacher.load_state_dict(self.student.state_dict())
        self.teacher.requires_grad_(False)
        self.register_buffer("center", torch.zeros(prototypes))

    def forward(self, online: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_prob = (self.student(_unit(online)) / self.student_temp).log_softmax(dim=-1)
        with torch.no_grad():
            teacher_logits = self.teacher(_unit(target))
            teacher_prob = ((teacher_logits - self.center) / self.teacher_temp).softmax(dim=-1)
            if self.training:
                batch_center = teacher_logits.mean(dim=0)
                self.center.mul_(self.center_momentum).add_(batch_center, alpha=1 - self.center_momentum)
        # student view i against teacher view j, i != j
        paired = -(teacher_prob.unsqueeze(0) * log_prob.unsqueeze(1)).sum(dim=-1)
        mask = ~torch.eye(paired.shape[0], dtype=torch.bool, device=paired.device)
        return paired[mask].mean()

    @torch.no_grad()
    def update_target(self, decay: float) -> None:
        for student, teacher in zip(self.student.parameters(), self.teacher.parameters()):
            teacher.mul_(decay).add_(student, alpha=1 - decay)
