"""Patch embedding frontend: cut the curve into patches and embed each patch as one token."""
from __future__ import annotations

import torch
from torch import nn


class PatchEmbeddingFrontend(nn.Module):
    """Each token is `bins_per_token` neighbouring bins of the curve.

    With 10-minute bins and 16 bins per token, one token covers 160 minutes and a
    4096-bin curve becomes 256 tokens. The embedding sees the values and which bins
    were real measurements, so a gap is information, not zeros posing as data.
    """

    def __init__(self, input_length: int, width: int, bins_per_token: int = 16) -> None:
        super().__init__()
        if input_length % bins_per_token != 0:
            raise ValueError(f"input length {input_length} is not a multiple of bins_per_token {bins_per_token}")
        self.bins_per_token = bins_per_token
        self.token_count = input_length // bins_per_token
        self.width = width
        self.numbers_per_token = bins_per_token
        self.embed = nn.Linear(2 * bins_per_token, width)

    def split_into_patches(self, values: torch.Tensor, observed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(batch, length) -> (batch, token_count, bins_per_token), for the values and for `observed`."""
        batch_size = values.shape[0]
        patch_values = values.reshape(batch_size, self.token_count, self.bins_per_token)
        patch_observed = observed.reshape(batch_size, self.token_count, self.bins_per_token)
        return patch_values, patch_observed

    def forward(self, values: torch.Tensor, observed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        patch_values, patch_observed = self.split_into_patches(values, observed)
        values_and_flags = torch.cat([patch_values, patch_observed.to(patch_values.dtype)], dim=-1)
        tokens = self.embed(values_and_flags)
        has_data = patch_observed.any(dim=-1)
        return tokens, has_data

    def reconstruction_targets(self, values: torch.Tensor, observed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """A pretraining objective rebuilds the patch values themselves."""
        return self.split_into_patches(values, observed)
