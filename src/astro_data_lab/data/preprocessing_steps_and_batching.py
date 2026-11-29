"""Preprocessing and batching: from a curve on disk to the batches a model sees.

An input representation (a recipe in data/input_representation_recipes/) lists steps in order:

    readings: {flux: pdcsap, drop_flagged: true}
    steps:
      - relative_to_median
      - subtract_running_median: {window_days: 1.0}
      - average_into_bins: {minutes: 10, bins: 4096}
      - divide_by_scatter
      - clip: {lowest: -30, highest: 5}

    preprocess = build_preprocessing(recipe)      # Curve -> float32 array, NaN where there is no data
    batches = make_batches(table, recipe, batch_size=64, workers=10)

Every step is a plain function (time, flux, **settings) -> (time, flux). To add a step,
write the function below and add it to STEPS. A step raises ValueError for a curve it
cannot use; such curves are left out of the batch and counted, never silently altered.
"""
from __future__ import annotations

import inspect
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import median_filter
from torch.utils.data import DataLoader, Dataset

from astro_data_lab.data.light_curve_download_and_storage import Curve, read_curve

MINUTES_BETWEEN_READINGS = 2.0
FLUX_COLUMN_OF = {"pdcsap": "flux", "sap": "sap_flux"}   # recipe word -> column of a Curve


# ---------------------------------------------------------------- the steps

def choose_readings(curve: Curve, flux: str = "pdcsap", drop_flagged: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Pick the flux column and drop readings that are missing or (optionally) flagged by TESS."""
    if flux not in FLUX_COLUMN_OF:
        raise ValueError(f"readings.flux must be one of {sorted(FLUX_COLUMN_OF)}, not '{flux}'")
    values = getattr(curve, FLUX_COLUMN_OF[flux])
    usable = np.isfinite(values) & np.isfinite(curve.time)
    if drop_flagged:
        usable &= curve.quality == 0
    if usable.sum() < 100:
        raise ValueError(f"TIC {curve.tic_id} sector {curve.sector}: only {int(usable.sum())} usable readings")
    return curve.time[usable].astype(np.float64), values[usable].astype(np.float64)


def relative_to_median(time: np.ndarray, flux: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Electrons per second -> fraction away from the curve's median (0.001 = 1000 ppm)."""
    median = np.median(flux)
    if not np.isfinite(median) or median <= 0:
        raise ValueError("the median flux is not positive (a failed background subtraction)")
    return time, flux / median - 1


def subtract_running_median(time: np.ndarray, flux: np.ndarray, window_days: float = 1.0, gap_days: float = 0.5,
                            clip_upward_sigma: float | None = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Remove slow changes, separately on each side of gaps longer than `gap_days`.

    Anything slower than about a third of the window goes: stellar rotation and pulsation
    are removed, transits (1 to 6 hours) stay. Upward outliers (flares) are clipped at
    `clip_upward_sigma` times the scatter; dips are never clipped.
    """
    detrended = np.empty_like(flux)
    readings_in_window = int(round(window_days * 1440 / MINUTES_BETWEEN_READINGS)) | 1   # an odd number
    readings_in_window = max(3, readings_in_window)
    segment_starts = np.r_[0, np.flatnonzero(np.diff(time) > gap_days) + 1]
    segment_ends = np.r_[segment_starts[1:], len(time)]
    for start, end in zip(segment_starts, segment_ends):
        segment = flux[start:end]
        trend = median_filter(segment, size=min(readings_in_window, len(segment)), mode="nearest")
        detrended[start:end] = segment - trend
    scatter = robust_scatter(detrended)
    if clip_upward_sigma is not None and scatter > 0:
        detrended = np.minimum(detrended, clip_upward_sigma * scatter)
    return time, detrended


def average_into_bins(time: np.ndarray, flux: np.ndarray, minutes: float = 10.0,
                      bins: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Average onto a fixed grid of `bins` bins starting at the first reading. Empty bins are NaN (a gap)."""
    first_time = float(time[0])
    bin_of_reading = np.floor((time - first_time) * 1440 / minutes).astype(int)
    inside = (bin_of_reading >= 0) & (bin_of_reading < bins)
    flux_sum = np.bincount(bin_of_reading[inside], weights=flux[inside], minlength=bins)
    readings = np.bincount(bin_of_reading[inside], minlength=bins)
    bin_centres = first_time + (np.arange(bins) + 0.5) * minutes / 1440
    averages = np.where(readings > 0, flux_sum / np.maximum(readings, 1), np.nan)
    return bin_centres, averages


def divide_by_scatter(time: np.ndarray, flux: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Put the curve in units of its own scatter, so quiet and noisy stars look alike."""
    scatter = robust_scatter(flux)
    if not np.isfinite(scatter) or scatter <= 0:
        raise ValueError("the curve is flat or empty")
    return time, flux / scatter


def clip(time: np.ndarray, flux: np.ndarray, lowest: float, highest: float) -> tuple[np.ndarray, np.ndarray]:
    return time, np.clip(flux, lowest, highest)


STEPS = {
    "relative_to_median": relative_to_median,
    "subtract_running_median": subtract_running_median,
    "average_into_bins": average_into_bins,
    "divide_by_scatter": divide_by_scatter,
    "clip": clip,
}


def robust_scatter(values: np.ndarray) -> float:
    """Standard deviation estimated from the median absolute deviation: ignores outliers and NaN."""
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def noise_ppm(time: np.ndarray, flux: np.ndarray, hours: float) -> float:
    """Scatter of `flux` averaged over `hours`, in parts per million.

    This is the noise a transit of that duration competes with.
    """
    bins = int(np.ceil((time[-1] - time[0]) * 24 / hours)) + 1
    _, averages = average_into_bins(time, flux, minutes=60 * hours, bins=bins)
    return 1e6 * robust_scatter(averages)


# ---------------------------------------------------------------- recipe -> preprocessing function

def steps_in(input_representation) -> list[tuple[str, dict]]:
    """[(step name, settings), ...] from the recipe. Unknown names or settings raise ValueError."""
    steps = []
    for item in input_representation.steps:
        if isinstance(item, str):
            name, settings = item, {}
        else:
            name, settings = list(item.items())[0]
            settings = settings or {}
        if name not in STEPS:
            raise ValueError(f"unknown preprocessing step '{name}'; known: {sorted(STEPS)}")
        try:
            inspect.signature(STEPS[name]).bind(None, None, **settings)
        except TypeError as error:
            raise ValueError(f"preprocessing step '{name}': {error}") from error
        steps.append((name, settings))
    return steps


def model_input_length(input_representation) -> int:
    """How many numbers the model receives per curve: the `bins` of the average_into_bins step."""
    for name, settings in steps_in(input_representation):
        if name == "average_into_bins":
            return int(settings.get("bins", 4096))
    raise ValueError("an input representation needs an average_into_bins step: models take a fixed-length input")


def columns_needed(input_representation) -> list[str]:
    """The curve columns this recipe reads, so that nothing else is loaded from disk."""
    flux = input_representation.readings.get("flux", "pdcsap")
    if flux not in FLUX_COLUMN_OF:
        raise ValueError(f"readings.flux must be one of {sorted(FLUX_COLUMN_OF)}, not '{flux}'")
    return ["time", FLUX_COLUMN_OF[flux], "quality"]


def build_preprocessing(input_representation):
    """Recipe -> function(Curve) -> float32 array of fixed length, NaN where there is no data."""
    steps = steps_in(input_representation)
    length = model_input_length(input_representation)

    def preprocess(curve: Curve) -> np.ndarray:
        time, flux = choose_readings(curve, **input_representation.readings)
        for name, settings in steps:
            time, flux = STEPS[name](time, flux, **settings)
        if flux.shape != (length,):
            raise ValueError(f"the steps produced {flux.shape} numbers, expected {length}")
        return flux.astype(np.float32)

    return preprocess


# ---------------------------------------------------------------- batches

class Batch(NamedTuple):
    values: torch.Tensor     # (batch, length) float32; 0 where there is no data
    observed: torch.Tensor   # (batch, length) bool; True where `values` is a real measurement
    labels: torch.Tensor     # (batch,) int64; all 0 when the table has no label column
    skipped: int             # curves left out: not on disk, or rejected by a preprocessing step


class CurveDataset(Dataset):
    """Reads and preprocesses one curve at a time, from local files only.

    `table` is a DataFrame with columns sector and tic_id, and optionally label.
    """

    def __init__(self, table: pd.DataFrame, input_representation) -> None:
        self.sectors = table.sector.tolist()
        self.tic_ids = table.tic_id.tolist()
        self.labels = table.label.astype(int).tolist() if "label" in table else [0] * len(table)
        self.preprocess = build_preprocessing(input_representation)
        self.columns = columns_needed(input_representation)

    def __len__(self) -> int:
        return len(self.tic_ids)

    def __getitem__(self, position: int):
        try:
            curve = read_curve(self.sectors[position], self.tic_ids[position], self.columns)
            return torch.from_numpy(self.preprocess(curve)), self.labels[position]
        except (FileNotFoundError, ValueError):
            return None   # counted as skipped in `collate`


def collate(items: list) -> Batch:
    """Stack preprocessed curves into one Batch. NaN (no data) becomes 0 with observed = False."""
    kept = [item for item in items if item is not None]
    skipped = len(items) - len(kept)
    if not kept:
        return Batch(torch.empty(0, 0), torch.empty(0, 0, dtype=torch.bool), torch.empty(0, dtype=torch.long), skipped)
    values = torch.stack([values for values, _ in kept])
    labels = torch.tensor([label for _, label in kept], dtype=torch.long)
    observed = torch.isfinite(values)
    return Batch(torch.nan_to_num(values, nan=0.0), observed, labels, skipped)


def make_batches(table: pd.DataFrame, input_representation, batch_size: int, workers: int, shuffle: bool = False,
                 seed: int = 0) -> DataLoader:
    """A PyTorch DataLoader: `workers` processes read and preprocess curves while the GPU trains."""
    return DataLoader(CurveDataset(table, input_representation), batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, collate_fn=collate, pin_memory=torch.cuda.is_available(),
                      generator=torch.Generator().manual_seed(seed))
