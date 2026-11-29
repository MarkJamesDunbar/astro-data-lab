"""Masked autoencoder objective: hide most of the curve, encode the rest, rebuild what was hidden.

The masked autoencoder of He et al. (2022); AudioMAE applies the same idea to audio.
"""
from __future__ import annotations

import torch
from torch import nn


def choose_hidden_tokens(has_data: torch.Tensor, mask_ratio: float, mask_span: int) -> torch.Tensor:
    """Hide about `mask_ratio` of the tokens that have data, in runs of `mask_span` tokens.

    Runs, not single tokens, stop the model from simply interpolating between neighbours.
    Returns (batch, token_count) bool, True where a token is hidden.
    """
    # The chance that a run starts at any one token, chosen so `mask_ratio` end up hidden.
    chance_a_run_starts = 1 - (1 - mask_ratio) ** (1 / mask_span)
    run_starts = torch.rand(has_data.shape, device=has_data.device) < chance_a_run_starts
    hidden = run_starts.clone()
    for offset in range(1, mask_span):
        hidden[:, offset:] |= run_starts[:, :-offset]
    return hidden & has_data


class MaskedAutoencoderObjective(nn.Module):
    """The encoder never sees the hidden tokens; a small decoder predicts their values.

    Loss: squared error on hidden, real measurements.
    Baseline: predicting 0 for them, which is the curve's own median after preprocessing.
    """

    def __init__(self, encoder: nn.Module, mask_ratio: float = 0.75, mask_span: int = 3, decoder_width: int = 128,
                 decoder_depth: int = 2, decoder_heads: int = 4) -> None:
        super().__init__()
        self.encoder = encoder
        self.mask_ratio = mask_ratio
        self.mask_span = mask_span
        self.to_decoder_width = nn.Linear(encoder.width, decoder_width)
        self.hidden_token = nn.Parameter(torch.zeros(1, 1, decoder_width))
        self.decoder_position = nn.Parameter(torch.zeros(1, encoder.token_count, decoder_width))
        nn.init.trunc_normal_(self.hidden_token, std=0.02)
        nn.init.trunc_normal_(self.decoder_position, std=0.02)
        layer = nn.TransformerEncoderLayer(decoder_width, decoder_heads, dim_feedforward=4 * decoder_width,
                                           dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerEncoder(layer, decoder_depth, enable_nested_tensor=False)
        self.predict_values = nn.Linear(decoder_width, encoder.frontend.numbers_per_token)

    def forward(self, values: torch.Tensor, observed: torch.Tensor,
                labels: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        targets, target_is_real = self.encoder.frontend.reconstruction_targets(values, observed)
        has_data = target_is_real.any(dim=-1)
        hidden = choose_hidden_tokens(has_data, self.mask_ratio, self.mask_span)

        # Encode the visible tokens only.
        encoded, was_encoded = self.encoder(values, observed, visible=~hidden)

        # Decode: every token that was not encoded is replaced by one learned "hidden" vector.
        decoder_input = self.to_decoder_width(encoded)
        decoder_input = torch.where(was_encoded.unsqueeze(-1), decoder_input, self.hidden_token.to(decoder_input.dtype))
        decoder_input = decoder_input + self.decoder_position
        ignore = ~has_data
        ignore[:, 0] = False   # a row with no data at all must still attend to something
        predicted = self.predict_values(self.decoder(decoder_input, src_key_padding_mask=ignore)).float()

        # Score only numbers that are both hidden and real measurements.
        counts = (target_is_real & hidden.unsqueeze(-1)).float()
        how_many = counts.sum().clamp_min(1)
        loss = ((predicted - targets) ** 2 * counts).sum() / how_many
        baseline_loss = (targets ** 2 * counts).sum() / how_many
        return loss, baseline_loss.detach()
