"""Evaluation: how good is a model, with intervals, against a classical baseline.

    pretraining_skill(objective, batches, device)      loss, baseline and skill on held-out curves
    predict_scores(head, batches, device)              (true labels, predicted scores)
    ranking_metrics(labels, scores, evaluation)        AUC, average precision, recall at fixed
                                                       false-positive rates, each with a 95% interval
    linear_probe(encoder, ...)                         the same metrics for a linear model on frozen features
    box_least_squares_scores(table)                    the classical transit search to beat
    evaluate_finished_run(run_name, split)             `lab evaluate`: score a finished run

Every ranking metric comes with a 95% interval from resampling the curves. With about
150 positive curves the intervals are wide: two models whose intervals overlap heavily
have not been told apart.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from astro_data_lab.data.curve_selection_and_labelling import candidate_curves, curves_for_epoch, curves_for_evaluation
from astro_data_lab.data.light_curve_download_and_storage import data_folder, read_curve
from astro_data_lab.data.preprocessing_steps_and_batching import (
    average_into_bins, choose_readings, make_batches, model_input_length, relative_to_median, robust_scatter,
    subtract_running_median,
)
from astro_data_lab.models.model_assembly_from_recipes import (
    build_encoder, build_finetuning_head, build_pretraining_objective,
)


# ---------------------------------------------------------------- ranking metrics

def area_under_roc_curve(labels: np.ndarray, scores: np.ndarray) -> float:
    """The chance that a random positive scores above a random negative. 0.5 = useless, 1 = perfect."""
    is_positive = labels == 1
    positives = is_positive.sum()
    negatives = (~is_positive).sum()
    rank_sum_of_positives = rankdata(scores)[is_positive].sum()
    return float((rank_sum_of_positives - positives * (positives + 1) / 2) / (positives * negatives))


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    """Area under the precision-recall curve. A random scorer gets the share of positives."""
    labels_best_first = labels[np.argsort(-scores, kind="mergesort")]
    precision_at_each_rank = np.cumsum(labels_best_first) / np.arange(1, len(labels) + 1)
    return float((precision_at_each_rank * labels_best_first).sum() / labels_best_first.sum())


def recall_at_false_positive_rate(labels: np.ndarray, scores: np.ndarray, false_positive_rate: float) -> float:
    """The share of positives found when the threshold lets through that share of the negatives."""
    threshold = np.quantile(scores[labels == 0], 1 - false_positive_rate)
    return float((scores[labels == 1] > threshold).mean())


def ranking_metrics_without_intervals(labels: np.ndarray, scores: np.ndarray, false_positive_rates: list) -> dict:
    metrics = {
        "auc": area_under_roc_curve(labels, scores),
        "average_precision": average_precision(labels, scores),
    }
    for rate in false_positive_rates:
        name = f"recall_at_{100 * rate:g}pct_false_positives"
        metrics[name] = recall_at_false_positive_rate(labels, scores, rate)
    return metrics


def ranking_metrics(labels, scores, evaluation, seed: int = 0) -> dict:
    """Each metric, plus `<metric>_low` and `<metric>_high`: its 95% interval from resampling the curves."""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if labels.min() == labels.max():
        raise ValueError("ranking metrics need at least one positive and one negative curve")
    rates = evaluation.false_positive_rates
    result = {"curves": len(labels), "positives": int(labels.sum())}
    result.update(ranking_metrics_without_intervals(labels, scores, rates))

    random = np.random.default_rng(seed)
    resampled_metrics = []
    for _ in range(evaluation.bootstrap_resamples):
        picked = random.integers(0, len(labels), len(labels))
        if labels[picked].min() != labels[picked].max():   # a resample needs both classes too
            resampled_metrics.append(ranking_metrics_without_intervals(labels[picked], scores[picked], rates))
    if resampled_metrics:
        for name in list(resampled_metrics[0]):
            values = [metrics[name] for metrics in resampled_metrics]
            result[f"{name}_low"] = float(np.quantile(values, 0.025))
            result[f"{name}_high"] = float(np.quantile(values, 0.975))
    return result


# ---------------------------------------------------------------- running a model over curves

def run_with_mixed_precision(device: torch.device):
    """Half-precision arithmetic on the GPU (faster, less memory); normal precision on the CPU."""
    return torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda")


@torch.no_grad()
def pretraining_skill(objective, batches, device: torch.device, seed: int = 0) -> dict:
    """Mean loss and baseline over held-out curves. skill = 1 - loss / baseline.

    The random choices an objective makes (which tokens to hide) are seeded here, so
    the same curves are hidden in the same places every epoch and epochs are comparable.
    """
    objective.eval()
    loss_sum = 0.0
    baseline_sum = 0.0
    curves_seen = 0
    with torch.random.fork_rng():   # leave the training run's own random state untouched
        torch.manual_seed(seed)
        for batch in batches:
            if len(batch.labels) == 0:
                continue
            values, observed, labels = batch.values.to(device), batch.observed.to(device), batch.labels.to(device)
            with run_with_mixed_precision(device):
                loss, baseline_loss = objective(values, observed, labels)
            loss_sum += loss.item() * len(labels)
            baseline_sum += baseline_loss.item() * len(labels)
            curves_seen += len(labels)
    return {
        "curves": curves_seen,
        "loss": loss_sum / max(curves_seen, 1),
        "baseline_loss": baseline_sum / max(curves_seen, 1),
        "skill": 1 - loss_sum / baseline_sum if baseline_sum else 0.0,
    }


@torch.no_grad()
def predict_scores(head, batches, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """(true labels, predicted scores). The score is the predicted probability of class 1."""
    head.eval()
    labels = []
    scores = []
    for batch in batches:
        if len(batch.labels) == 0:
            continue
        with run_with_mixed_precision(device):
            class_scores = head.class_scores(batch.values.to(device), batch.observed.to(device))
        probability_of_class_1 = torch.softmax(class_scores.float(), dim=1)[:, 1]
        scores.extend(probability_of_class_1.cpu().tolist())
        labels.extend(batch.labels.tolist())
    return np.array(labels), np.array(scores)


@torch.no_grad()
def encoder_features(encoder, batches, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """(features, labels): one feature vector per curve from a frozen encoder.

    The features are the mean and the maximum of the encoded tokens. The maximum is
    there so that a short event (a transit is a few tokens) is not averaged away.
    """
    encoder.eval()
    features = []
    labels = []
    for batch in batches:
        if len(batch.labels) == 0:
            continue
        with run_with_mixed_precision(device):
            tokens, was_encoded = encoder(batch.values.to(device), batch.observed.to(device))
        tokens = tokens.float()
        encoded_count = was_encoded.sum(dim=1, keepdim=True).clamp_min(1)
        mean_of_tokens = tokens.sum(dim=1) / encoded_count          # tokens that were not encoded are zero
        max_of_tokens = tokens.masked_fill(~was_encoded.unsqueeze(-1), -1e4).amax(dim=1)
        features.append(torch.cat([mean_of_tokens, max_of_tokens], dim=1).cpu())
        labels.append(batch.labels)
    return torch.cat(features), torch.cat(labels)


def linear_probe(encoder, training_batches, evaluation_batches, device: torch.device, evaluation) -> dict:
    """Fit logistic regression on frozen encoder features; report ranking metrics on the evaluation curves.

    This asks: has pretraining already made the classes separable, before any finetuning?
    """
    training_features, training_labels = encoder_features(encoder, training_batches, device)
    evaluation_features, evaluation_labels = encoder_features(encoder, evaluation_batches, device)
    mean = training_features.mean(dim=0)
    spread = training_features.std(dim=0).clamp_min(1e-6)
    training_features = (training_features - mean) / spread
    evaluation_features = (evaluation_features - mean) / spread

    weights = torch.zeros(training_features.shape[1], requires_grad=True)
    offset = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([weights, offset], max_iter=200, line_search_fn="strong_wolfe")

    def loss_and_gradients():
        optimizer.zero_grad()
        predictions = training_features @ weights + offset
        loss = torch.nn.functional.binary_cross_entropy_with_logits(predictions, training_labels.float())
        loss = loss + 1e-3 * weights.square().sum()   # a little shrinkage keeps the fit stable
        loss.backward()
        return loss

    optimizer.step(loss_and_gradients)
    scores = (evaluation_features @ weights + offset).detach().numpy()
    return {"training_curves": len(training_labels), **ranking_metrics(evaluation_labels.numpy(), scores, evaluation)}


# ---------------------------------------------------------------- the classical baseline

def box_least_squares_score(sector_and_tic_id: tuple[int, int]) -> float:
    """Box Least Squares transit search on one curve: fitted depth / its uncertainty at the best period.

    Run on the detrended, 10-minute binned curve. Periods 0.5 to 14 days (two transits
    must fit in one sector), durations 1 to 6 hours. NaN if the curve cannot be used.
    """
    from astropy.timeseries import BoxLeastSquares

    try:
        sector, tic_id = sector_and_tic_id
        curve = read_curve(sector, tic_id, columns=["time", "flux", "quality"])
        time, flux = relative_to_median(*choose_readings(curve))
        time, flux = average_into_bins(*subtract_running_median(time, flux))
    except (FileNotFoundError, ValueError):
        return float("nan")
    has_data = np.isfinite(flux)
    time, flux = time[has_data], flux[has_data]
    longest_period = min(14.0, (time[-1] - time[0]) / 2)
    periods = np.exp(np.linspace(np.log(0.5), np.log(longest_period), 4000))
    durations_days = np.array([1.0, 1.5, 2.0, 3.0, 4.0, 6.0]) / 24
    search = BoxLeastSquares(time, flux, dy=np.full_like(flux, robust_scatter(flux)))
    result = search.power(periods, durations_days)
    best = int(np.nanargmax(result.power))
    return float(result.depth_snr[best])


def box_least_squares_scores(table: pd.DataFrame, workers: int = 10) -> np.ndarray:
    jobs = zip(table.sector.tolist(), table.tic_id.tolist())
    with ProcessPoolExecutor(workers) as pool:
        return np.array(list(pool.map(box_least_squares_score, jobs, chunksize=8)))


# ---------------------------------------------------------------- `lab evaluate`

def evaluate_finished_run(run_name: str, split: str = "validation", with_bls_baseline: bool = False) -> dict:
    """Score a finished run's best checkpoint on one split. The test split is only ever read here."""
    from astro_data_lab.recipe_settings_and_loading import load_saved_experiment
    from astro_data_lab.training.training_loop_and_run_records import add_evaluation_to_mlflow

    run_folder = data_folder() / "runs" / run_name
    experiment = load_saved_experiment(run_folder / "run.yaml")
    training = experiment.training
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    encoder = build_encoder(experiment.architecture, model_input_length(experiment.input_representation))
    if experiment.stage == "pretrain":
        model = build_pretraining_objective(experiment.pretraining_objective, encoder)
    else:
        model = build_finetuning_head(experiment.finetuning_head, encoder)
    checkpoint = torch.load(run_folder / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.to(device)

    def batches_of(table: pd.DataFrame):
        return make_batches(table, experiment.input_representation, training.batch_size, training.workers)

    candidates = candidate_curves(experiment.curve_selection)
    table = curves_for_evaluation(candidates, experiment.curve_selection, split, training.seed)
    if experiment.stage == "pretrain":
        result = pretraining_skill(model, batches_of(table), device)
        if experiment.linear_probe_curves:
            probe_selection = experiment.linear_probe_curves
            probe_candidates = candidate_curves(probe_selection)
            probe_training, _, _ = curves_for_epoch(probe_candidates, probe_selection, epoch=1, seed=training.seed)
            table = curves_for_evaluation(probe_candidates, probe_selection, split, training.seed)
            result["linear_probe"] = linear_probe(encoder, batches_of(probe_training), batches_of(table), device,
                                                  experiment.evaluation)
    else:
        labels, scores = predict_scores(model, batches_of(table), device)
        result = ranking_metrics(labels, scores, experiment.evaluation)

    if with_bls_baseline and "label" in table:
        scores = box_least_squares_scores(table, training.workers)
        usable = np.isfinite(scores)
        result["box_least_squares"] = ranking_metrics(table.label.to_numpy()[usable], scores[usable],
                                                      experiment.evaluation)

    result = {"run": run_name, "split": split, "checkpoint_epoch": checkpoint["epoch"], **result}
    (run_folder / f"evaluation_on_{split}.json").write_text(json.dumps(result, indent=2))
    add_evaluation_to_mlflow(checkpoint["mlflow_run_id"], split, result)
    print(json.dumps(result, indent=2))
    return result
