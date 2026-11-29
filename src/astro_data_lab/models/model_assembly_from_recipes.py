"""Model assembly: every model component by name, and how recipes become a model.

    encoder   = build_encoder(experiment.architecture, input_length)
    objective = build_pretraining_objective(experiment.pretraining_objective, encoder)
    head      = build_finetuning_head(experiment.finetuning_head, encoder)

    loss, baseline_loss = objective(values, observed, labels)    # the same call for a head

`values` is (batch, length) float and `observed` is (batch, length) bool, True where
`values` is a real measurement.

To add a component: write its file in the matching folder (frontends/, backbones/,
pretraining_objectives/, finetuning_heads/) and add one line to the lists below. Its
settings in a recipe are passed straight to its __init__.
"""
from __future__ import annotations

import torch
from torch import nn

from astro_data_lab.models.backbones.transformer_backbone import TransformerBackbone
from astro_data_lab.models.finetuning_heads.attention_pooling_classifier_head import AttentionPoolingClassifierHead
from astro_data_lab.models.frontends.patch_embedding_frontend import PatchEmbeddingFrontend
from astro_data_lab.models.pretraining_objectives.masked_autoencoder_objective import MaskedAutoencoderObjective

FRONTENDS = {"patch_embedding": PatchEmbeddingFrontend}
BACKBONES = {"transformer": TransformerBackbone}
PRETRAINING_OBJECTIVES = {"masked_autoencoder": MaskedAutoencoderObjective}
FINETUNING_HEADS = {"attention_pooling_classifier": AttentionPoolingClassifierHead}


class Encoder(nn.Module):
    """A frontend followed by a backbone: model input -> one encoded vector per token."""

    def __init__(self, frontend: nn.Module, backbone: nn.Module) -> None:
        super().__init__()
        self.frontend = frontend
        self.backbone = backbone
        self.width = frontend.width
        self.token_count = frontend.token_count

    def forward(self, values: torch.Tensor, observed: torch.Tensor,
                visible: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """-> encoded (batch, token_count, width), zero where not encoded;
              was_encoded (batch, token_count) bool.

        A token is encoded when it has data and, if `visible` is given, is visible.
        """
        tokens, has_data = self.frontend(values, observed)
        was_encoded = has_data if visible is None else has_data & visible
        return self.backbone(tokens, was_encoded), was_encoded


def build_encoder(architecture, input_length: int) -> Encoder:
    """Architecture recipe + length of the model input -> Encoder."""
    frontend = build_component(FRONTENDS, architecture.frontend, "frontend",
                               input_length=input_length, width=architecture.width)
    backbone = build_component(BACKBONES, architecture.backbone, "backbone",
                               token_count=frontend.token_count, width=architecture.width)
    return Encoder(frontend, backbone)


def build_pretraining_objective(settings: dict, encoder: Encoder) -> nn.Module:
    return build_component(PRETRAINING_OBJECTIVES, settings, "pretraining objective", encoder=encoder)


def build_finetuning_head(settings: dict, encoder: Encoder) -> nn.Module:
    return build_component(FINETUNING_HEADS, settings, "finetuning head", encoder=encoder)


def build_component(available: dict, settings: dict, kind: str, **built_in_arguments) -> nn.Module:
    """Look a component up by its `name` setting and create it with its other settings."""
    settings = dict(settings)
    name = settings.pop("name", None)
    if name not in available:
        raise ValueError(f"unknown {kind} '{name}'; available: {sorted(available)}")
    try:
        return available[name](**built_in_arguments, **settings)
    except TypeError as error:
        raise ValueError(f"{kind} '{name}': {error}") from error


def load_encoder_weights(encoder: Encoder, checkpoint_path) -> None:
    """Copy the encoder's weights from a finished run. The rest of that run's model is not used."""
    saved_weights = torch.load(checkpoint_path, map_location="cpu", weights_only=True)["model"]
    encoder_weights = {}
    for name, weight in saved_weights.items():
        if name.startswith("encoder."):
            encoder_weights[name.removeprefix("encoder.")] = weight
    encoder.load_state_dict(encoder_weights)
