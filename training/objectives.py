from __future__ import annotations

import torch
from torch.nn import functional as F


def next_token_loss(logits: torch.Tensor, labels: torch.Tensor, loss_mask: torch.Tensor | None = None) -> torch.Tensor:
    vocab = logits.shape[-1]
    per_token = F.cross_entropy(logits.reshape(-1, vocab), labels.reshape(-1), ignore_index=-100, reduction='none')
    per_token = per_token.view_as(labels).float()
    active = (labels != -100).float()
    if loss_mask is not None:
        active = active * loss_mask.float()
    denom = active.sum().clamp_min(1.0)
    return (per_token * active).sum() / denom
