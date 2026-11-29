"""A transformer encoder over patches of a binned light curve, with two heads.

    encoder = LightCurveTransformer(width=256, depth=12, patch=16)
    tokens  = encoder(x, mask)                  # (batch, 4096/16, width)
    logits  = ClassifierHead(encoder)(x, mask)  # (batch, 2): is there a transit-like signal?
    loss    = masked_reconstruction_loss(encoder, head, x, mask)   # self-supervised pretraining

Input is `model_input` from preprocessing: (batch, 1, 4096) noise-normalised flux with
mask (batch, 4096) False in gaps and padding. Each token is one patch of 16 bins
(160 minutes); the token embedding sees both the values and which bins were real, so
gaps are information, not zeros pretending to be data. Patches with no data at all
are excluded from attention.

Sizes: width 256 / depth 12 is ~9.6M parameters and trains on a 6 GB GPU at batch 64
with mixed precision. The architecture is deliberately plain (pre-norm encoder, learned
positions, attention pooling) so every piece can be read and changed.
"""
from __future__ import annotations

import torch
from torch import nn


class LightCurveTransformer(nn.Module):
    def __init__(self, width: int = 256, depth: int = 12, heads: int = 8, patch: int = 16,
                 length: int = 4096, dropout: float = 0.1):
        super().__init__()
        if length % patch:
            raise ValueError("length must be a multiple of patch")
        self.patch, self.width, self.tokens = patch, width, length // patch
        self.embed = nn.Linear(2 * patch, width)           # values and validity bits of one patch
        self.position = nn.Parameter(torch.zeros(1, self.tokens, width))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, width))  # replaces hidden patches in pretraining
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        nn.init.trunc_normal_(self.position, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def patchify(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(B,1,L), (B,L) -> values (B,T,P), valid bits (B,T,P), token has any data (B,T)."""
        batch = x.shape[0]
        values = x[:, 0].reshape(batch, self.tokens, self.patch)
        valid = mask.reshape(batch, self.tokens, self.patch)
        return values, valid, valid.any(-1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor,
                hide: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (tokens (B,T,width), token_present (B,T)). `hide` (B,T) marks patches whose
        content is replaced by the mask token (pretraining); they still attend and are attended to."""
        values, valid, present = self.patchify(x, mask)
        tokens = self.embed(torch.cat([values, valid.to(values.dtype)], -1))
        if hide is not None:
            tokens = torch.where(hide.unsqueeze(-1), self.mask_token.to(tokens.dtype), tokens)
            present = present | hide
        tokens = tokens + self.position
        # Rows with no present token at all would give NaN attention; keep the first token.
        present = present.clone()
        present[:, 0] |= ~present.any(1)
        tokens = self.encoder(tokens, src_key_padding_mask=~present)
        return self.norm(tokens), present


class AttentionPool(nn.Module):
    """Weighted average of tokens with learned weights; ignores absent tokens.
    Better than a plain mean for a localised event (a transit is a few tokens long)."""
    def __init__(self, width: int):
        super().__init__()
        self.score = nn.Linear(width, 1)

    def forward(self, tokens: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        scores = self.score(tokens).squeeze(-1).masked_fill(~present, float("-inf"))
        weights = torch.softmax(scores, dim=1)
        return (weights.unsqueeze(-1) * tokens).sum(1)


class ClassifierHead(nn.Module):
    """Encoder + attention pooling + linear layer -> class logits. Same (x, mask) -> logits
    interface as SimpleCNN, so the training loop does not care which model it gets."""
    def __init__(self, encoder: LightCurveTransformer, num_classes: int = 2, freeze_encoder: bool = False):
        super().__init__()
        self.encoder, self.pool = encoder, AttentionPool(encoder.width)
        self.head = nn.Sequential(nn.LayerNorm(encoder.width), nn.Dropout(0.1), nn.Linear(encoder.width, num_classes))
        self.freeze_encoder = freeze_encoder

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.freeze_encoder:
            with torch.no_grad():
                tokens, present = self.encoder(x, mask)
        else:
            tokens, present = self.encoder(x, mask)
        return self.head(self.pool(tokens, present))


class ReconstructionHead(nn.Module):
    """Predict the values of each patch from its token (used only in pretraining)."""
    def __init__(self, encoder: LightCurveTransformer):
        super().__init__()
        self.encoder = encoder
        self.predict = nn.Linear(encoder.width, encoder.patch)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, hide: torch.Tensor) -> torch.Tensor:
        tokens, _ = self.encoder(x, mask, hide=hide)
        return self.predict(tokens)   # (B, T, P)


def span_mask(present: torch.Tensor, fraction: float, span: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """Choose ~`fraction` of present tokens to hide, in contiguous spans of `span` tokens.

    Spans (not single tokens) stop the model from solving the task by interpolating
    between neighbours; it has to use the longer-range structure of the curve.
    """
    batch, tokens = present.shape
    starts = torch.rand(batch, tokens, generator=generator, device=present.device) < fraction / span
    hide = starts.clone()
    for offset in range(1, span):
        hide[:, offset:] |= starts[:, :-offset]
    return hide & present


def masked_reconstruction_loss(head: ReconstructionHead, x: torch.Tensor, mask: torch.Tensor,
                               fraction: float = 0.4, span: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    """MSE between predicted and true values on hidden patches, counting only real bins.

    Returns (loss, baseline) where baseline is the MSE of predicting 0 (the curve's
    normalised mean) on the same bins: skill = 1 - loss / baseline. Skill near 0 means
    the model has learned nothing beyond the trivial prediction.
    """
    values, valid, present = head.encoder.patchify(x, mask)
    hide = span_mask(present, fraction, span)
    predicted = head(x, mask, hide)
    weight = (valid & hide.unsqueeze(-1)).to(predicted.dtype)
    count = weight.sum().clamp_min(1)
    loss = ((predicted - values) ** 2 * weight).sum() / count
    baseline = (values ** 2 * weight).sum() / count
    return loss, baseline.detach()
