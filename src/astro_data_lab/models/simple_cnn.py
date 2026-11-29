"""A small full-curve CNN for demonstrating the training plumbing."""
import torch
from torch import nn


class SimpleCNN(nn.Module):
    def __init__(self, filters: int = 16, kernel_size: int = 61):
        super().__init__()
        if filters < 1 or kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("filters must be positive and kernel_size must be positive and odd")
        self.conv = nn.Conv1d(1, filters, kernel_size, padding=kernel_size // 2)
        self.head = nn.Linear(filters, 2)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        features = torch.relu(self.conv(x * 100))
        features = features.masked_fill(~mask.unsqueeze(1), float("-inf"))
        return self.head(features.amax(dim=-1))
