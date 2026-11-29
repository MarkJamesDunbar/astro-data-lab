"""Training: one loop for pretraining and finetuning, and the record each run leaves behind.

    lab run <experiment> [setting=value ...] [--resume]

    run_experiment(experiment)    choose curves -> build the model -> (train one epoch -> validate) x epochs
    train_one_epoch(...)          one pass with gradient updates

A run writes to ASTRO_DATA_DIR/runs/<name>/:
    run.yaml         every setting, the git commit, and hashes of the index and label table
    metrics.jsonl    every number logged, one line each
    last.pt          everything needed to resume
    best.pt          the model weights at the best validation score

The same is recorded in MLflow. If MLflow cannot be reached, the run stops before doing
any work.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")   # keeps an MLflow advert out of the run output
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import requests  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from astro_data_lab.data.curve_selection_and_labelling import candidate_curves, curves_for_epoch  # noqa: E402
from astro_data_lab.data.light_curve_download_and_storage import data_folder  # noqa: E402
from astro_data_lab.data.preprocessing_steps_and_batching import make_batches, model_input_length  # noqa: E402
from astro_data_lab.models.model_assembly_from_recipes import (  # noqa: E402
    build_encoder, build_finetuning_head, build_pretraining_objective, load_encoder_weights,
)
from astro_data_lab.recipe_settings_and_loading import Experiment, as_plain_data  # noqa: E402
from astro_data_lab.training.evaluation_metrics_and_baselines import (  # noqa: E402
    linear_probe, predict_scores, pretraining_skill, ranking_metrics, run_with_mixed_precision,
)


def run_experiment(experiment: Experiment, resume: bool = False) -> Path:
    run_folder = data_folder() / "runs" / experiment.name
    mlflow_address = find_mlflow_server()
    if resume and not (run_folder / "last.pt").exists():
        raise FileNotFoundError(f"nothing to resume in {run_folder}")
    if not resume and run_folder.exists():
        raise FileExistsError(f"{run_folder} already exists; pass name=<a new name>, or --resume")

    training = experiment.training
    settings = as_plain_data(experiment)
    torch.manual_seed(training.seed)
    np.random.seed(training.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Data: which curves go in.
    candidates = candidate_curves(experiment.curve_selection)
    probe_candidates = candidate_curves(experiment.linear_probe_curves) if experiment.linear_probe_curves else None
    training_curves, validation_curves, coverage = curves_for_epoch(candidates, experiment.curve_selection,
                                                                    epoch=1, seed=training.seed)
    if training_curves.empty or validation_curves.empty:
        raise ValueError("no curves on disk for this curve selection; run `lab download` (and `lab labels`) first")

    def batches_of(table, shuffle: bool = False, seed: int = training.seed):
        return make_batches(table, experiment.input_representation, training.batch_size, training.workers,
                            shuffle, seed)

    # 2. Model: an encoder, wrapped by the pretraining objective or finetuning head that is trained.
    encoder = build_encoder(experiment.architecture, model_input_length(experiment.input_representation))
    if experiment.start_from and not resume:
        load_encoder_weights(encoder, data_folder() / "runs" / experiment.start_from / "best.pt")
    if experiment.stage == "pretrain":
        model = build_pretraining_objective(experiment.pretraining_objective, encoder).to(device)
    else:
        model = build_finetuning_head(experiment.finetuning_head, encoder).to(device)
    steps_per_epoch = math.ceil(len(training_curves) / training.batch_size)
    optimizer, learning_rate_schedule = make_optimizer(model, training, training.epochs * steps_per_epoch)
    gradient_scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    progress = {"epoch": 0, "step": 0, "best_score": -math.inf, "mlflow_run_id": None}

    if resume:
        saved = torch.load(run_folder / "last.pt", map_location="cpu", weights_only=True)
        if saved["settings"] != settings:
            raise ValueError("the recipes changed since this run started; --resume needs the same settings")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        learning_rate_schedule.load_state_dict(saved["learning_rate_schedule"])
        gradient_scaler.load_state_dict(saved["gradient_scaler"])
        progress = saved["progress"]

    # 3. Record what this run is, then train.
    run_folder.mkdir(parents=True, exist_ok=True)
    provenance = describe_code_and_data_versions()
    (run_folder / "run.yaml").write_text(yaml.safe_dump({**settings, "provenance": provenance}, sort_keys=False))
    mlflow.set_tracking_uri(mlflow_address)
    mlflow.set_experiment(experiment.stage)
    with mlflow.start_run(run_id=progress["mlflow_run_id"], run_name=experiment.name) as mlflow_run:
        progress["mlflow_run_id"] = mlflow_run.info.run_id
        if not resume:
            mlflow.log_params({name: str(value)[:500] for name, value in flatten(settings).items()})
            mlflow.log_param("model_parameters", sum(parameter.numel() for parameter in model.parameters()))
            mlflow.set_tags(provenance)
            mlflow.log_artifact(str(run_folder / "run.yaml"))

        def record(group: str, numbers: dict, step: int) -> None:
            """Write one group of numbers to metrics.jsonl, to MLflow and to the terminal."""
            with (run_folder / "metrics.jsonl").open("a") as file:
                file.write(json.dumps({"group": group, "step": step, **numbers}) + "\n")
            plain_numbers = {f"{group}/{name}": float(value) for name, value in numbers.items()
                             if isinstance(value, (int, float))}
            mlflow.log_metrics(plain_numbers, step=step)
            print(json.dumps({group: numbers, "step": step}), flush=True)

        for epoch in range(progress["epoch"] + 1, training.epochs + 1):
            if epoch > 1:   # redraw from what is on disk now: a download may be running alongside
                training_curves, validation_curves, coverage = curves_for_epoch(
                    candidates, experiment.curve_selection, epoch, training.seed)
            epoch_batches = batches_of(training_curves, shuffle=True, seed=training.seed + epoch)
            epoch_summary, progress["step"] = train_one_epoch(
                model, epoch_batches, optimizer, learning_rate_schedule, gradient_scaler, device,
                progress["step"], record)
            record("epoch", {"epoch": epoch, **coverage, **epoch_summary}, progress["step"])

            scores = validate(model, experiment, batches_of, validation_curves, probe_candidates, device)
            record("validation", {"epoch": epoch, **scores}, epoch)
            score = scores["skill"] if experiment.stage == "pretrain" else scores["auc"]
            is_best = score > progress["best_score"]
            progress["best_score"] = max(score, progress["best_score"])
            progress["epoch"] = epoch

            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "learning_rate_schedule": learning_rate_schedule.state_dict(),
                        "gradient_scaler": gradient_scaler.state_dict(),
                        "settings": settings, "progress": progress}, run_folder / "last.pt")
            if is_best:
                torch.save({"model": model.state_dict(), "epoch": epoch,
                            "mlflow_run_id": progress["mlflow_run_id"]}, run_folder / "best.pt")
        mlflow.log_artifact(str(run_folder / "best.pt"))
    print(f"finished: {run_folder} (best validation score {progress['best_score']:.4f})")
    return run_folder


def make_optimizer(model, training, total_steps: int):
    """AdamW. The learning rate rises linearly for `warmup_steps`, then follows a cosine down to 10% of its peak."""
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=training.learning_rate, weight_decay=training.weight_decay)

    def share_of_peak_learning_rate(step: int) -> float:
        if step < training.warmup_steps:
            return (step + 1) / training.warmup_steps
        steps_after_warmup = max(1, total_steps - training.warmup_steps)
        progress = min(1.0, (step - training.warmup_steps) / steps_after_warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, share_of_peak_learning_rate)
    return optimizer, schedule


def train_one_epoch(model, batches, optimizer, learning_rate_schedule, gradient_scaler, device, step: int, record,
                    record_every_steps: int = 25) -> tuple[dict, int]:
    """One pass over `batches` with gradient updates. Returns (summary of the epoch, step count).

    `model` is a pretraining objective or a finetuning head: model(values, observed, labels)
    returns (loss, baseline_loss), and skill = 1 - loss / baseline_loss.
    data_wait_share is the share of the epoch spent waiting for batches rather than computing.
    """
    model.train()
    loss_sum = 0.0
    baseline_sum = 0.0
    curves_trained = 0
    curves_skipped = 0
    seconds_waiting_for_data = 0.0
    started = time.perf_counter()
    waiting_since = started

    def summary() -> dict:
        elapsed = time.perf_counter() - started
        return {
            "loss": loss_sum / max(curves_trained, 1),
            "skill": 1 - loss_sum / baseline_sum if baseline_sum else 0.0,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "curves": curves_trained,
            "skipped": curves_skipped,
            "curves_per_second": curves_trained / elapsed,
            "data_wait_share": seconds_waiting_for_data / elapsed,
        }

    for batch in batches:
        seconds_waiting_for_data += time.perf_counter() - waiting_since
        curves_skipped += batch.skipped
        if len(batch.labels) > 0:
            values = batch.values.to(device, non_blocking=True)
            observed = batch.observed.to(device, non_blocking=True)
            labels = batch.labels.to(device, non_blocking=True)
            with run_with_mixed_precision(device):
                loss, baseline_loss = model(values, observed, labels)
            if not torch.isfinite(loss):
                raise RuntimeError(f"the loss became non-finite at step {step}")

            optimizer.zero_grad(set_to_none=True)
            gradient_scaler.scale(loss).backward()
            gradient_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            gradient_scaler.step(optimizer)
            gradient_scaler.update()
            learning_rate_schedule.step()

            step += 1
            loss_sum += loss.item() * len(labels)
            baseline_sum += baseline_loss.item() * len(labels)
            curves_trained += len(labels)
            if step % record_every_steps == 0:
                record("training", summary(), step)
        waiting_since = time.perf_counter()
    return summary(), step


def validate(model, experiment: Experiment, batches_of, validation_curves, probe_candidates, device) -> dict:
    """Finetuning: ranking metrics with intervals.
    Pretraining: skill on held-out curves, plus a linear probe if the experiment names one."""
    if experiment.stage == "finetune":
        labels, scores = predict_scores(model, batches_of(validation_curves), device)
        return ranking_metrics(labels, scores, experiment.evaluation)

    scores = pretraining_skill(model, batches_of(validation_curves), device)
    if probe_candidates is not None:
        probe_training, probe_validation, _ = curves_for_epoch(
            probe_candidates, experiment.linear_probe_curves, epoch=1, seed=experiment.training.seed)
        probe = linear_probe(model.encoder, batches_of(probe_training), batches_of(probe_validation), device,
                             experiment.evaluation)
        for name, value in probe.items():
            scores[f"linear_probe_{name}"] = value
    return scores


# ---------------------------------------------------------------- run records

def find_mlflow_server() -> str:
    """The MLflow address, after checking that the server answers."""
    address = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    try:
        requests.get(f"{address}/health", timeout=5).raise_for_status()
    except requests.RequestException as error:
        raise ConnectionError(f"MLflow at {address} cannot be reached ({type(error).__name__}). "
                              "Every run is recorded there, so start it first.") from error
    return address


def describe_code_and_data_versions() -> dict:
    """What is needed to repeat a run: the code version and the data it read."""
    repository = Path(__file__).resolve().parents[3]

    def git(*arguments: str) -> str:
        result = subprocess.run(["git", "-C", str(repository), *arguments], capture_output=True, text=True)
        return result.stdout.strip()

    def sha256_of(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "missing"

    return {
        "git_commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": "yes" if git("status", "--porcelain") else "no",
        "index_sha256": sha256_of(data_folder() / "index.parquet"),
        "labels_sha256": sha256_of(data_folder() / "labels.parquet"),
    }


def flatten(nested: dict, prefix: str = "") -> dict:
    """{"training": {"epochs": 3}} -> {"training.epochs": 3}"""
    flat = {}
    for name, value in nested.items():
        if isinstance(value, dict):
            flat.update(flatten(value, prefix=f"{prefix}{name}."))
        else:
            flat[f"{prefix}{name}"] = value
    return flat


def add_evaluation_to_mlflow(mlflow_run_id: str, split: str, result: dict) -> None:
    """Attach the numbers from `lab evaluate` to the run's MLflow record."""
    mlflow.set_tracking_uri(find_mlflow_server())
    with mlflow.start_run(run_id=mlflow_run_id):
        numbers = {f"{split}/{name}": float(value) for name, value in flatten(result).items()
                   if isinstance(value, (int, float))}
        mlflow.log_metrics(numbers)
