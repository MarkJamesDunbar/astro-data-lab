"""Tests for models/: shapes, gaps, and what a hidden token may and may not influence. CPU only."""
import tempfile
import unittest

import torch

from astro_data_lab.models.model_assembly_from_recipes import (
    build_encoder, build_finetuning_head, build_pretraining_objective, load_encoder_weights,
)
from astro_data_lab.models.pretraining_objectives.masked_autoencoder_objective import choose_hidden_tokens
from astro_data_lab.recipe_settings_and_loading import Architecture

INPUT_LENGTH = 256
BINS_PER_TOKEN = 16
TOKEN_COUNT = INPUT_LENGTH // BINS_PER_TOKEN
TINY_ARCHITECTURE = Architecture(
    width=32,
    frontend={"name": "patch_embedding", "bins_per_token": BINS_PER_TOKEN},
    backbone={"name": "transformer", "depth": 2, "heads": 4, "dropout": 0.0},
)
TINY_MASKED_AUTOENCODER = {"name": "masked_autoencoder", "mask_ratio": 0.5, "mask_span": 2, "decoder_width": 32,
                           "decoder_depth": 1, "decoder_heads": 4}


def curves_with_gaps(curves: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """Random curves with a gap over tokens 2 and 3 of every row, and no data at all in the last row."""
    torch.manual_seed(0)
    values = torch.randn(curves, INPUT_LENGTH)
    observed = torch.ones(curves, INPUT_LENGTH, dtype=torch.bool)
    observed[:, 2 * BINS_PER_TOKEN:4 * BINS_PER_TOKEN] = False
    observed[-1] = False
    return values * observed, observed


class Encoder(unittest.TestCase):
    def test_tokens_without_data_are_not_encoded(self):
        encoder = build_encoder(TINY_ARCHITECTURE, INPUT_LENGTH).eval()
        encoded, was_encoded = encoder(*curves_with_gaps())
        self.assertEqual(encoded.shape, (4, TOKEN_COUNT, 32))
        self.assertEqual(was_encoded[0].tolist(), [True, True, False, False] + [True] * 12)
        self.assertFalse(was_encoded[-1].any())
        self.assertTrue(torch.isfinite(encoded).all())
        self.assertEqual(encoded[~was_encoded].abs().max().item(), 0.0)

    def test_hidden_tokens_cannot_influence_the_visible_ones(self):
        encoder = build_encoder(TINY_ARCHITECTURE, INPUT_LENGTH).eval()
        values, observed = curves_with_gaps(2)
        visible = torch.zeros(2, TOKEN_COUNT, dtype=torch.bool)
        visible[:, :6] = True
        encoded, was_encoded = encoder(values, observed, visible)
        changed_values = values.clone()
        changed_values[:, 6 * BINS_PER_TOKEN:] += 5.0          # change only what is hidden
        encoded_again, _ = encoder(changed_values, observed, visible)
        self.assertEqual(was_encoded[0].tolist(), [True, True, False, False, True, True] + [False] * 10)
        torch.testing.assert_close(encoded, encoded_again)

    def test_encoding_a_curve_does_not_depend_on_the_rest_of_the_batch(self):
        encoder = build_encoder(TINY_ARCHITECTURE, INPUT_LENGTH).eval()
        values, observed = curves_with_gaps(4)
        observed[1, :8 * BINS_PER_TOKEN] = False                # row 1 has fewer tokens than row 0
        together, _ = encoder(values, observed)
        alone, _ = encoder(values[1:2], observed[1:2])
        torch.testing.assert_close(together[1:2], alone, atol=1e-5, rtol=1e-4)

    def test_mistakes_in_an_architecture_recipe_are_reported(self):
        unknown_backbone = Architecture(width=32, frontend=TINY_ARCHITECTURE.frontend, backbone={"name": "resnet"})
        misspelt_setting = Architecture(width=32, frontend=TINY_ARCHITECTURE.frontend,
                                        backbone={"name": "transformer", "layers": 3})
        self.assertRaises(ValueError, build_encoder, TINY_ARCHITECTURE, INPUT_LENGTH + 1)   # not whole tokens
        self.assertRaises(ValueError, build_encoder, unknown_backbone, INPUT_LENGTH)
        self.assertRaises(ValueError, build_encoder, misspelt_setting, INPUT_LENGTH)


class MaskedAutoencoder(unittest.TestCase):
    def test_the_requested_share_is_hidden_in_runs_and_never_where_there_is_no_data(self):
        torch.manual_seed(0)
        has_data = torch.ones(64, 256, dtype=torch.bool)
        has_data[:, :32] = False
        hidden = choose_hidden_tokens(has_data, mask_ratio=0.75, mask_span=3)
        self.assertFalse(hidden[:, :32].any())
        self.assertAlmostEqual(hidden[:, 32:].float().mean().item(), 0.75, delta=0.03)
        starts_of_runs = (hidden[:, 33:] & ~hidden[:, 32:-1]).sum().item()
        self.assertGreater(hidden.sum().item() / starts_of_runs, 3)    # runs average longer than the span

    def test_loss_is_finite_and_trains_the_encoder(self):
        objective = build_pretraining_objective(TINY_MASKED_AUTOENCODER, build_encoder(TINY_ARCHITECTURE, INPUT_LENGTH))
        loss, baseline_loss = objective(*curves_with_gaps())
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(baseline_loss.item(), 0)
        self.assertGreater(objective.encoder.frontend.embed.weight.grad.abs().sum().item(), 0)

    def test_a_batch_with_no_data_gives_zero_loss_not_nan(self):
        objective = build_pretraining_objective(TINY_MASKED_AUTOENCODER, build_encoder(TINY_ARCHITECTURE, INPUT_LENGTH))
        loss, _ = objective(torch.zeros(2, INPUT_LENGTH), torch.zeros(2, INPUT_LENGTH, dtype=torch.bool))
        self.assertEqual(loss.item(), 0.0)


class ClassifierHead(unittest.TestCase):
    def test_every_curve_gets_finite_scores_including_one_with_no_data(self):
        head = build_finetuning_head({"name": "attention_pooling_classifier"}, build_encoder(TINY_ARCHITECTURE, INPUT_LENGTH))
        scores = head.class_scores(*curves_with_gaps())
        self.assertEqual(scores.shape, (4, 2))
        self.assertTrue(torch.isfinite(scores).all())

    def test_a_frozen_encoder_is_not_trained_but_the_head_is(self):
        encoder = build_encoder(TINY_ARCHITECTURE, INPUT_LENGTH)
        head = build_finetuning_head({"name": "attention_pooling_classifier", "freeze_encoder": True}, encoder)
        values, observed = curves_with_gaps()
        loss, baseline_loss = head(values, observed, torch.tensor([0, 1, 0, 1]))
        loss.backward()
        self.assertAlmostEqual(baseline_loss.item(), 0.6931, places=3)     # ln 2: guessing between two classes
        self.assertTrue(all(parameter.grad is None for parameter in encoder.parameters()))
        self.assertIsNotNone(head.classify[-1].weight.grad)

    def test_pretrained_encoder_weights_load_into_a_new_classifier(self):
        pretrained = build_pretraining_objective(TINY_MASKED_AUTOENCODER, build_encoder(TINY_ARCHITECTURE, INPUT_LENGTH))
        new_encoder = build_encoder(TINY_ARCHITECTURE, INPUT_LENGTH)
        with tempfile.NamedTemporaryFile(suffix=".pt") as checkpoint:
            torch.save({"model": pretrained.state_dict()}, checkpoint.name)
            load_encoder_weights(new_encoder, checkpoint.name)
        torch.testing.assert_close(new_encoder.frontend.embed.weight, pretrained.encoder.frontend.embed.weight)
        torch.testing.assert_close(new_encoder.backbone.position, pretrained.encoder.backbone.position)

    def test_an_unknown_component_name_lists_what_is_available(self):
        encoder = build_encoder(TINY_ARCHITECTURE, INPUT_LENGTH)
        with self.assertRaisesRegex(ValueError, "masked_autoencoder"):
            build_pretraining_objective({"name": "jepa"}, encoder)


if __name__ == "__main__":
    unittest.main()
