"""Train a model on light curves: python -m astro_data_lab.experiment CONFIG --output DIRECTORY

Five plain functions, used in this order by `run_experiment` and by the notebook:

    config               = load_experiment("experiments/x.toml")
    training, validation = select_tables(labels, config, epoch)
    model                = build_model(config)
    measurements         = train_epoch(model, loader, optimizer, device, config)
    scores               = evaluate(model, loader, device, config)

Settings live in a TOML file (see experiments/*.toml). Labels come from `labels.py`,
preprocessing from `preprocessing.py`, models from `models/`. Nothing is hidden: the
training loop is ~30 lines and is meant to be read.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from astro_data_lab.dataset import LightCurveDataset, pad_collate
from astro_data_lab.lightcurves import cache_dir, is_cached
from astro_data_lab.metrics import average_precision, recall_at_fpr, report, roc_auc
from astro_data_lab.models.simple_cnn import SimpleCNN
from astro_data_lab.models.transformer import (
    ClassifierHead, LightCurveTransformer, ReconstructionHead, masked_reconstruction_loss,
)
from astro_data_lab.preprocessing import model_input, relative_flux

TRANSFORMS = {"relative_flux": relative_flux, "model_input": model_input}


@dataclass(frozen=True)
class Experiment:
    # data: the labels CSV written by `python -m astro_data_lab.lab labels` (see labels.py)
    objective: str = "classify"          # classify (label 1 vs 0) | reconstruct (self-supervised, labels unused)
    negatives_per_positive: float = 5.0  # classify: negatives are resampled every epoch
    curves_per_epoch: int = 0            # reconstruct: 0 = every eligible training-split curve
    cached_only: bool = False            # reconstruct: use only curves already on disk (no downloads)
    # model
    transform: str = "model_input"
    model: str = "transformer"           # transformer | simple_cnn
    width: int = 256
    depth: int = 12
    patch: int = 16
    pretrained: str = ""                 # checkpoint whose encoder weights to start from
    freeze_encoder: bool = False
    mask_fraction: float = 0.4           # reconstruct: share of tokens hidden
    mask_span: int = 3                   # reconstruct: hidden tokens come in runs of this length
    # optimisation
    epochs: int = 1
    batch_size: int = 32
    workers: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 0.05
    warmup_steps: int = 200
    seed: int = 0

    def __post_init__(self):
        if self.objective not in ("classify", "reconstruct"):
            raise ValueError("objective must be classify or reconstruct")
        if self.model not in ("transformer", "simple_cnn") or self.transform not in TRANSFORMS:
            raise ValueError("unknown model or transform")
        if self.model == "transformer" and self.transform != "model_input":
            raise ValueError("the transformer needs the fixed-length model_input transform")
        if self.objective == "reconstruct" and self.model != "transformer":
            raise ValueError("reconstruct needs the transformer")


def load_experiment(path: str | Path) -> Experiment:
    with Path(path).open("rb") as stream:
        return Experiment(**tomllib.load(stream))


def labels_path() -> Path:
    return cache_dir().parent / "labels" / "verified.csv"


# ------------------------------------------------------------------ 1. which curves

def select_tables(labels: pd.DataFrame, config: Experiment, epoch: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """-> (training, validation) tables with data_uri, label, tic_id. Test stars never appear.

    classify     every training positive + `negatives_per_positive` x as many negatives, a fresh
                 negative sample each epoch; validation = all validation positives + 10x negatives.
    reconstruct  `curves_per_epoch` training curves (labels forced to 0, unused), optionally only
                 ones already cached; 1000 validation curves.
    """
    seed = config.seed + 1_000_003 * (epoch - 1)
    train, val = labels[labels.split == "train"], labels[labels.split == "validation"]
    if config.objective == "reconstruct":
        pool = train[train.label != -1]
        if config.cached_only:
            pool = pool[pool.data_uri.map(is_cached)]
        n = len(pool) if config.curves_per_epoch == 0 else min(config.curves_per_epoch, len(pool))
        training = pool.sample(n, random_state=seed).assign(label=0)
        validation = val[val.label != -1].sample(min(1000, (val.label != -1).sum()), random_state=config.seed).assign(label=0)
    else:
        pos, neg = train[train.label == 1], train[train.label == 0]
        training = pd.concat([pos, neg.sample(min(len(neg), round(config.negatives_per_positive * len(pos))), random_state=seed)])
        training = training.sample(frac=1, random_state=seed)
        vpos, vneg = val[val.label == 1], val[val.label == 0]
        validation = pd.concat([vpos, vneg.sample(min(len(vneg), 10 * len(vpos)), random_state=config.seed)])
    if set(training.tic_id) & set(validation.tic_id):
        raise ValueError("a star appears in both training and validation")
    return training.reset_index(drop=True), validation.reset_index(drop=True)


def make_loader(table: pd.DataFrame, config: Experiment, shuffle: bool = False) -> DataLoader:
    return DataLoader(LightCurveDataset(table, TRANSFORMS[config.transform]), batch_size=config.batch_size,
                      shuffle=shuffle, num_workers=config.workers, collate_fn=pad_collate,
                      pin_memory=torch.cuda.is_available())


# ------------------------------------------------------------------ 2. the model

def build_model(config: Experiment) -> torch.nn.Module:
    """Config -> module with forward(x, mask). Loads pretrained encoder weights if given."""
    if config.model == "simple_cnn":
        return SimpleCNN()
    encoder = LightCurveTransformer(config.width, config.depth, patch=config.patch)
    if config.pretrained:
        state = torch.load(config.pretrained, map_location="cpu", weights_only=True)["model"]
        encoder.load_state_dict({k.removeprefix("encoder."): v for k, v in state.items() if k.startswith("encoder.")})
    if config.objective == "reconstruct":
        return ReconstructionHead(encoder)
    if config.freeze_encoder:
        for parameter in encoder.parameters():
            parameter.requires_grad_(False)
    return ClassifierHead(encoder, freeze_encoder=config.freeze_encoder)


def make_optimizer(model, config: Experiment, steps_per_epoch: int):
    """AdamW; learning rate warms up linearly, then follows a cosine down to 10% of the peak."""
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=config.learning_rate, weight_decay=config.weight_decay)
    total = max(1, config.epochs * steps_per_epoch)

    def factor(step):
        if step < config.warmup_steps:
            return (step + 1) / config.warmup_steps
        progress = min(1.0, (step - config.warmup_steps) / max(1, total - config.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def loss_for(model, x, mask, y, config: Experiment) -> tuple[torch.Tensor, float]:
    """-> (loss, trivial baseline). For classification the baseline is log(2) (guessing)."""
    if config.objective == "reconstruct":
        loss, baseline = masked_reconstruction_loss(model, x, mask, config.mask_fraction, config.mask_span)
        return loss, float(baseline)
    return torch.nn.functional.cross_entropy(model(x, mask), y), math.log(2)


# ------------------------------------------------------------------ 3. train and evaluate

def train_epoch(model, loader, optimizer, device, config: Experiment, scheduler=None, log_every: int = 25) -> dict:
    """One pass over `loader` with gradient updates. Returns mean loss, skill and timings."""
    model.train()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    total_loss = total_baseline = seen = 0
    wait = compute = 0.0
    started = last = time.perf_counter()
    for step, (x, mask, y) in enumerate(loader, 1):
        now = time.perf_counter(); wait += now - last
        x, mask, y = x.to(device, non_blocking=True), mask.to(device, non_blocking=True), y.to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            loss, baseline = loss_for(model, x, mask, y, config)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update()
        if scheduler is not None:
            scheduler.step()
        total_loss += loss.item() * len(y); total_baseline += baseline * len(y); seen += len(y)
        last = time.perf_counter(); compute += last - now
        if step % log_every == 0 or step == len(loader):
            summary = {"step": step, "steps": len(loader), "curves": seen, "mean_loss": total_loss / seen,
                       "skill": 1 - total_loss / total_baseline, "learning_rate": optimizer.param_groups[0]["lr"],
                       "elapsed_s": last - started, "data_wait_s": wait, "compute_s": compute,
                       "curves_per_s": seen / (last - started)}
            if mlflow.active_run():
                mlflow.log_metrics({f"training/{k}": v for k, v in summary.items()}, step=step)
            print(json.dumps(summary), flush=True)
    return summary


def evaluate(model, loader, device, config: Experiment) -> dict:
    """classify -> AUC, average precision, recall at 1% / 5% false positives, confusion at 0.5,
    plus per-curve scores; reconstruct -> loss, baseline and skill = 1 - loss / baseline."""
    model.eval()
    truth, scores, total_loss, total_baseline = [], [], 0.0, 0.0
    with torch.no_grad():
        for x, mask, y in loader:
            x, mask = x.to(device), mask.to(device)
            if config.objective == "reconstruct":
                loss, baseline = loss_for(model, x, mask, y, config)
                total_loss += loss.item() * len(y); total_baseline += baseline * len(y)
            else:
                scores += torch.softmax(model(x, mask).float(), 1)[:, 1].cpu().tolist()
            truth += y.tolist()
    if config.objective == "reconstruct":
        return {"curves": len(truth), "loss": total_loss / len(truth), "baseline": total_baseline / len(truth),
                "skill": 1 - total_loss / total_baseline}
    summary = report(truth, [int(s >= 0.5) for s in scores])
    return {"curves": len(truth), "positives": int(sum(truth)), "auc": roc_auc(truth, scores),
            "average_precision": average_precision(truth, scores),
            "recall_at_1pct_fpr": recall_at_fpr(truth, scores, 0.01), "recall_at_5pct_fpr": recall_at_fpr(truth, scores, 0.05),
            "balanced_accuracy": summary.balanced_accuracy, "confusion": summary.confusion.tolist(),
            "scores": scores, "truth": truth}


# ------------------------------------------------------------------ 4. a whole run

def run_experiment(config: Experiment, output: str | Path) -> dict:
    """select -> build -> (train_epoch -> evaluate) x epochs; logs to MLflow, saves best.pt / last.pt."""
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    labels = pd.read_csv(labels_path())
    torch.manual_seed(config.seed); np.random.seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    training, validation = select_tables(labels, config)
    model = build_model(config).to(device)
    optimizer, scheduler = make_optimizer(model, config, math.ceil(len(training) / config.batch_size))
    validation_loader = make_loader(validation, config)
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment(config.objective)
    history, best = [], -np.inf
    with mlflow.start_run(run_name=output.name):
        mlflow.log_params({**asdict(config), "parameters": sum(p.numel() for p in model.parameters()),
                           "training_curves": len(training), "validation_curves": len(validation)})
        for epoch in range(1, config.epochs + 1):
            if epoch > 1:
                training, _ = select_tables(labels, config, epoch)
            measurements = train_epoch(model, make_loader(training, config, shuffle=True), optimizer, device, config, scheduler)
            result = evaluate(model, validation_loader, device, config)
            scores, truth = result.pop("scores", None), result.pop("truth", None)
            if scores is not None:
                pd.DataFrame({"data_uri": validation.data_uri, "label": truth, "score": scores}).to_csv(
                    output / f"epoch-{epoch}-scores.csv", index=False)
            mlflow.log_metrics({f"validation/{k}": v for k, v in result.items() if isinstance(v, (int, float))}, step=epoch)
            history.append({"epoch": epoch, "training": measurements, "validation": result})
            (output / "results.json").write_text(json.dumps({"config": asdict(config), "epochs": history}, indent=2))
            checkpoint = {"model": model.state_dict(), "config": asdict(config), "epoch": epoch}
            torch.save(checkpoint, output / "last.pt")
            score = result.get("auc", result.get("skill"))
            if score > best:
                best = score; torch.save(checkpoint, output / "best.pt")
            print(json.dumps({"epoch": epoch, "validation": result}), flush=True)
        for name in ("results.json", "best.pt"):
            mlflow.log_artifact(str(output / name))
    return {"best_validation_score": best, "epochs": history}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_experiment(load_experiment(args.config), args.output)
