"""Tests for recipes, the training loop, evaluation and the command line. CPU only, no MLflow, no network."""
import contextlib
import io
import tempfile
import unittest

import numpy as np
import torch
import yaml

from astro_data_lab import command_line_interface
from astro_data_lab import recipe_settings_and_loading as recipes
from astro_data_lab.data.preprocessing_steps_and_batching import Batch, model_input_length
from astro_data_lab.models.model_assembly_from_recipes import (
    build_encoder, build_finetuning_head, build_pretraining_objective,
)
from astro_data_lab.training import evaluation_metrics_and_baselines as evaluation
from astro_data_lab.training import training_loop_and_run_records as training_loop

PRETRAIN = "pretrain_masked_autoencoder_on_flux_with_stellar_variability"
TINY_ARCHITECTURE = recipes.Architecture(width=32, frontend={"name": "patch_embedding", "bins_per_token": 16},
                                         backbone={"name": "transformer", "depth": 1, "heads": 4, "dropout": 0.0})
CPU = torch.device("cpu")


class Recipes(unittest.TestCase):
    def test_every_experiment_in_the_repository_loads_and_builds_its_model(self):
        experiment_names = sorted(path.stem for path in recipes.EXPERIMENTS_FOLDER.glob("*.yaml"))
        self.assertGreaterEqual(len(experiment_names), 4)
        for name in experiment_names:
            experiment = recipes.load_experiment(name)
            self.assertEqual(experiment.name, name)
            encoder = build_encoder(experiment.architecture, model_input_length(experiment.input_representation))
            if experiment.stage == "pretrain":
                build_pretraining_objective(experiment.pretraining_objective, encoder)
            else:
                build_finetuning_head(experiment.finetuning_head, encoder)
            if experiment.start_from:
                self.assertIn(experiment.start_from, experiment_names)

    def test_overrides_change_one_run_and_not_the_recipe_files(self):
        changed = recipes.load_experiment(PRETRAIN, [
            "training.epochs=7", "pretraining_objective.mask_ratio=0.5", "name=trial",
            "architecture=transformer_64_wide_2_deep_for_smoke_tests", "architecture.backbone.depth=1",
            "curve_selection.curves_per_epoch=100", "evaluation.linear_probe_on=null"])
        self.assertEqual((changed.name, changed.training.epochs), ("trial", 7))
        self.assertEqual(changed.pretraining_objective["mask_ratio"], 0.5)
        self.assertEqual((changed.architecture.width, changed.architecture.backbone["depth"]), (64, 1))
        self.assertEqual((changed.curve_selection.curves_per_epoch, changed.linear_probe_curves), (100, None))
        unchanged = recipes.load_experiment(PRETRAIN)
        self.assertEqual((unchanged.training.epochs, unchanged.architecture.width), (3, 256))

    def test_typos_and_impossible_combinations_are_errors(self):
        for override in ("training.epoch=1", "trainin.epochs=1", "architecture=does_not_exist", "epochs",
                         "finetuning_head.name=attention_pooling_classifier",       # both an objective and a head
                         "curve_selection=sectors_01_32_transit_labels",            # labels for pretraining
                         "curve_selection.fraction=0", "curve_selection.task=planets",
                         "evaluation.linear_probe_on=sector_01_all_curves_unlabelled"):
            with self.assertRaises(ValueError, msg=override):
                recipes.load_experiment(PRETRAIN, [override])

    def test_a_saved_run_loads_back_exactly_as_it_was_trained(self):
        experiment = recipes.load_experiment(PRETRAIN, ["training.epochs=2"])
        saved = {**recipes.as_plain_data(experiment), "provenance": {"git_commit": "abc"}}
        with tempfile.NamedTemporaryFile("w", suffix=".yaml") as file:
            yaml.safe_dump(saved, file)
            self.assertEqual(recipes.load_saved_experiment(file.name), experiment)

    def test_the_command_line_reports_a_bad_recipe_in_one_line(self):
        with self.assertRaises(SystemExit) as stopped, contextlib.redirect_stderr(io.StringIO()):
            command_line_interface.main(["run", PRETRAIN, "training.epoch=1"])
        self.assertIn("unknown setting ['epoch']", str(stopped.exception))


class RankingMetrics(unittest.TestCase):
    def test_metrics_match_values_worked_out_by_hand(self):
        labels = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.4, 0.35, 0.8])
        self.assertAlmostEqual(evaluation.area_under_roc_curve(labels, scores), 0.75)      # 3 of 4 pairs ordered right
        self.assertAlmostEqual(evaluation.average_precision(labels, scores), (1 / 1 + 2 / 3) / 2)
        self.assertEqual(evaluation.recall_at_false_positive_rate(labels, scores, 0.0), 0.5)   # only 0.8 beats 0.4

    def test_tied_scores_count_as_half(self):
        self.assertAlmostEqual(evaluation.area_under_roc_curve(np.array([0, 1, 0, 1]), np.full(4, 0.5)), 0.5)

    def test_intervals_bracket_the_value_and_narrow_with_more_curves(self):
        random = np.random.default_rng(0)
        settings = recipes.Evaluation(false_positive_rates=[0.05], bootstrap_resamples=200)

        def width_of_auc_interval(curves: int) -> float:
            labels = (random.random(curves) < 0.2).astype(int)
            result = evaluation.ranking_metrics(labels, labels + random.normal(0, 1, curves), settings)
            self.assertLess(result["auc_low"], result["auc"])
            self.assertLess(result["auc"], result["auc_high"])
            self.assertIn("recall_at_5pct_false_positives_low", result)
            return result["auc_high"] - result["auc_low"]

        self.assertLess(width_of_auc_interval(4000), width_of_auc_interval(250))

    def test_one_class_only_is_an_error(self):
        self.assertRaises(ValueError, evaluation.ranking_metrics, [1, 1], [0.2, 0.3], recipes.Evaluation())


class TrainingLoop(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.encoder = build_encoder(TINY_ARCHITECTURE, input_length=256)
        # Class 1 curves carry a dip in one place; class 0 curves are noise.
        values = torch.randn(64, 256)
        labels = torch.arange(64) % 2
        values[labels == 1, 96:112] -= 4.0
        observed = torch.ones(16, 256, dtype=torch.bool)
        self.batches = [Batch(values[start:start + 16], observed, labels[start:start + 16], skipped=1)
                        for start in range(0, 64, 16)]

    def test_training_learns_a_simple_task_and_reports_what_happened(self):
        settings = recipes.Training(learning_rate=3e-3, warmup_steps=2, weight_decay=0.0)
        head = build_finetuning_head({"name": "attention_pooling_classifier"}, self.encoder)
        optimizer, schedule = training_loop.make_optimizer(head, settings, total_steps=120)
        gradient_scaler = torch.amp.GradScaler("cuda", enabled=False)
        recorded_at_steps = []

        def record(group, numbers, step):
            recorded_at_steps.append(step)

        step = 0
        for _ in range(30):
            summary, step = training_loop.train_one_epoch(head, self.batches, optimizer, schedule, gradient_scaler,
                                                          CPU, step, record, record_every_steps=50)
        self.assertEqual((step, recorded_at_steps), (120, [50, 100]))
        self.assertEqual((summary["curves"], summary["skipped"]), (64, 4))
        self.assertGreater(summary["skill"], 0.5)                     # far better than guessing
        self.assertTrue(0 <= summary["data_wait_share"] <= 1)
        labels, scores = evaluation.predict_scores(head, self.batches, CPU)
        self.assertGreater(evaluation.area_under_roc_curve(labels, scores), 0.95)

    def test_pretraining_skill_is_the_same_every_time_it_is_measured(self):
        objective = build_pretraining_objective({"name": "masked_autoencoder", "decoder_width": 32, "decoder_depth": 1},
                                                self.encoder)
        first = evaluation.pretraining_skill(objective, self.batches, CPU)
        second = evaluation.pretraining_skill(objective, self.batches, CPU)
        self.assertEqual(first, second)
        self.assertEqual(first["curves"], 64)

    def test_the_linear_probe_separates_an_easy_task_without_changing_the_encoder(self):
        weights_before = [parameter.clone() for parameter in self.encoder.parameters()]
        probe = evaluation.linear_probe(self.encoder, self.batches, self.batches, CPU,
                                        recipes.Evaluation(bootstrap_resamples=20))
        self.assertTrue(all(torch.equal(before, after) for before, after in zip(weights_before, self.encoder.parameters())))
        self.assertEqual(probe["training_curves"], 64)
        self.assertGreater(probe["auc"], 0.9)

    def test_learning_rate_warms_up_then_decays_to_a_tenth(self):
        settings = recipes.Training(learning_rate=1.0, warmup_steps=10)
        head = build_finetuning_head({"name": "attention_pooling_classifier"}, self.encoder)
        optimizer, schedule = training_loop.make_optimizer(head, settings, total_steps=110)
        learning_rates = []
        for _ in range(110):
            learning_rates.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            schedule.step()
        self.assertAlmostEqual(learning_rates[0], 0.1)
        self.assertAlmostEqual(learning_rates[9], 1.0)
        self.assertAlmostEqual(learning_rates[-1], 0.1, places=2)
        self.assertTrue(all(earlier >= later for earlier, later in zip(learning_rates[10:], learning_rates[11:])))

    def test_nested_settings_are_flattened_for_mlflow(self):
        nested = {"training": {"epochs": 3}, "pretraining_objective": {"name": "x"}, "stage": "pretrain"}
        self.assertEqual(training_loop.flatten(nested),
                         {"training.epochs": 3, "pretraining_objective.name": "x", "stage": "pretrain"})


if __name__ == "__main__":
    unittest.main()
