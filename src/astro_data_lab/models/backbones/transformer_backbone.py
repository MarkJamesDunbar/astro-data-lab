"""Transformer backbone: a plain pre-norm transformer encoder with learned positions."""
from __future__ import annotations

import torch
from torch import nn


class TransformerBackbone(nn.Module):
    """Encodes the tokens that are present and returns zeros for the rest.

    Tokens that are not present (no data, or hidden by a pretraining objective) are
    removed before the transformer runs, so they cost nothing and cannot leak into the
    others. With 75% of tokens hidden the transformer does about a quarter of the work.
    """

    def __init__(self, token_count: int, width: int, depth: int = 12, heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.width = width
        self.position = nn.Parameter(torch.zeros(1, token_count, width))
        nn.init.trunc_normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(width, heads, dim_feedforward=4 * width, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.layers = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(width)

    def forward(self, tokens: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        tokens = tokens + self.position

        # 1. Move each row's present tokens to the front and cut the rest off.
        #    A stable sort on "is absent" keeps the present tokens in their original order.
        longest_row = max(1, int(present.sum(dim=1).max()))
        original_positions = (~present).to(torch.int8).argsort(dim=1, stable=True)[:, :longest_row]
        is_present = present.gather(1, original_positions)
        gather_index = original_positions.unsqueeze(-1).expand(-1, -1, self.width)
        shortened = tokens.gather(1, gather_index)

        # 2. Run the transformer on the shortened rows. Rows with fewer present tokens
        #    than the longest row are padded, and the padding is ignored by attention.
        ignore = ~is_present
        ignore[:, 0] = False   # a row with no data at all must still attend to something
        encoded = self.final_norm(self.layers(shortened, src_key_padding_mask=ignore))
        encoded = encoded * is_present.unsqueeze(-1)

        # 3. Put the encoded tokens back where they came from; everything else stays zero.
        everything = encoded.new_zeros(tokens.shape)
        return everything.scatter(1, gather_index, encoded)
