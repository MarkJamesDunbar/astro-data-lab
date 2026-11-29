"""Attention pooling classifier head: weigh the tokens, average them, classify the average."""
from __future__ import annotations

import math

import torch
from torch import nn


class AttentionPoolingClassifierHead(nn.Module):
    """Encoder + learned attention pooling + one linear layer.

    Attention pooling, not a plain mean, because a transit is a few tokens out of 256:
    the head learns which tokens to look at.
    Loss: cross-entropy against the labels. Baseline: guessing every class equally.
    """

    def __init__(self, encoder: nn.Module, classes: int = 2, freeze_encoder: bool = False, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = encoder
        self.classes = classes
        self.freeze_encoder = freeze_encoder
        self.token_importance = nn.Linear(encoder.width, 1)
        self.classify = nn.Sequential(nn.LayerNorm(encoder.width), nn.Dropout(dropout), nn.Linear(encoder.width, classes))
        if freeze_encoder:
            for parameter in encoder.parameters():
                parameter.requires_grad_(False)

    def class_scores(self, values: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        """One score (logit) per class, shape (batch, classes)."""
        train_the_encoder = self.training and not self.freeze_encoder
        with torch.set_grad_enabled(train_the_encoder):
            tokens, present = self.encoder(values, observed)
        importance = self.token_importance(tokens).squeeze(-1)
        importance = importance.masked_fill(~present, float("-inf"))
        weights = torch.softmax(importance, dim=1)
        weights = torch.nan_to_num(weights)   # a curve with no data at all gets all-zero weights
        pooled = (weights.unsqueeze(-1) * tokens).sum(dim=1)
        return self.classify(pooled)

    def forward(self, values: torch.Tensor, observed: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        loss = nn.functional.cross_entropy(self.class_scores(values, observed).float(), labels)
        baseline_loss = torch.tensor(math.log(self.classes), device=loss.device)
        return loss, baseline_loss
