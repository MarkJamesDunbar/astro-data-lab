"""Preprocessing: raw LightCurve -> arrays a model can use.

    relative_flux(curve)      -> (readings,) median-normalised flux, gaps removed   (simple demo)
    clean(curve)              -> (time, flux) finite, unflagged, median-normalised
    detrend(time, flux)       -> flux with slow stellar variability removed
    bin_to_grid(time, flux)   -> fixed 10-minute grid from sector start, NaN in gaps
    model_input(curve)        -> (4096,) detrended, binned, noise-normalised, NaN in gaps
    curve_summary(curve)      -> dict of time span, gaps, cadence and noise levels

Choices follow common transit-search practice: a running median much longer
than a transit (1 day vs. 1-6 h) removes variability without eating transits,
positive outliers (flares) are clipped, and the result is expressed in units of
the curve's own noise so shallow transits on quiet stars and deep transits on
noisy stars look alike to a detector.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

from astro_data_lab.lightcurves import LightCurve

CADENCE_MINUTES = 2.0
BIN_MINUTES = 10.0
GRID_LENGTH = 4096             # 4096 x 10 min = 28.4 days, longer than any sector
DETREND_WINDOW_DAYS = 1.0
SEGMENT_GAP_DAYS = 0.5         # detrend each side of the mid-sector downlink gap separately


def relative_flux(curve: LightCurve) -> np.ndarray:
    """Raw curve -> finite, unflagged flux / median - 1, shape (readings,).

    Removing readings hides time gaps from the model. No resampling is performed.
    """
    return clean(curve)[1]


def clean(curve: LightCurve) -> tuple[np.ndarray, np.ndarray]:
    """Keep finite, unflagged readings; express flux as a fraction away from the median."""
    keep = (curve.quality == 0) & np.isfinite(curve.flux) & np.isfinite(curve.time)
    time, flux = curve.time[keep].astype(np.float64), curve.flux[keep].astype(np.float64)
    if flux.size < 100:
        raise ValueError(f"Too few usable readings ({flux.size}): {curve.data_uri}")
    median = np.median(flux)
    if not np.isfinite(median) or median <= 0:
        raise ValueError(f"Cannot normalise flux: {curve.data_uri}")
    return time, flux / median - 1


def robust_std(values: np.ndarray) -> float:
    """Standard deviation estimated from the median absolute deviation (ignores outliers)."""
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def detrend(time: np.ndarray, flux: np.ndarray, window_days: float = DETREND_WINDOW_DAYS) -> np.ndarray:
    """Subtract a running median taken over `window_days`, separately on each side of large gaps.

    The window (default 1 day) is far longer than a transit (1-6 h), so transits survive
    while rotation and other slow trends are removed. Trends shorter than ~window/3 are
    not removed. Upward outliers beyond 3 sigma are clipped (flares, cosmic rays); dips are kept.

    Measured on injected box transits: depth is attenuated by ~2% (1 h) to ~7% (6 h) on a
    quiet star, and by up to ~13% on a star with 5000 ppm variability (a running median is
    biased on steep local slopes). Fine for detection in noise units; do not use the
    detrended depth for planet characterisation.
    """
    out = np.empty_like(flux)
    size = max(3, int(round(window_days * 1440 / CADENCE_MINUTES)) | 1)  # odd number of cadences
    breaks = np.flatnonzero(np.diff(time) > SEGMENT_GAP_DAYS) + 1
    for start, stop in zip(np.r_[0, breaks], np.r_[breaks, len(time)]):
        segment = flux[start:stop]
        trend = median_filter(segment, size=min(size, len(segment)), mode="nearest")
        out[start:stop] = segment - trend
    sigma = robust_std(out)
    if sigma > 0:
        out = np.minimum(out, 3 * sigma)
    return out


def bin_to_grid(time: np.ndarray, flux: np.ndarray, start: float, bin_minutes: float = BIN_MINUTES,
                length: int = GRID_LENGTH) -> np.ndarray:
    """Average readings into fixed bins from `start`; bins with no reading are NaN."""
    index = np.floor((time - start) * 1440 / bin_minutes).astype(int)
    inside = (index >= 0) & (index < length)
    total = np.bincount(index[inside], weights=flux[inside], minlength=length)
    count = np.bincount(index[inside], minlength=length)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def model_input(curve: LightCurve) -> np.ndarray:
    """Raw curve -> (GRID_LENGTH,) float32: detrended, 10-minute binned, in units of the
    binned noise, NaN where there is no data. `pad_collate` turns NaN into mask=False.
    """
    time, flux = clean(curve)
    grid = bin_to_grid(time, detrend(time, flux), start=float(time[0]))
    sigma = robust_std(grid)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"Flat or empty curve: {curve.data_uri}")
    return np.clip(grid / sigma, -30, 5).astype(np.float32)


def curve_summary(curve: LightCurve) -> dict:
    """Facts about one curve, for data analysis and label checks (no model involved).

    noise_ppm_Nh is the scatter of the detrended flux binned to N hours, in parts per
    million: the noise a transit of that duration competes with (a CDPP-like number).
    """
    time, flux = clean(curve)
    detrended = detrend(time, flux)
    gaps = np.diff(time)
    noise = {}
    for hours in (1, 2, 3, 4, 6):
        binned = bin_to_grid(time, detrended, start=float(time[0]), bin_minutes=60 * hours,
                             length=int(np.ceil((time[-1] - time[0]) * 24 / hours)) + 1)
        noise[f"noise_ppm_{hours}h"] = 1e6 * robust_std(binned)
    return {
        "data_uri": curve.data_uri, "tic_id": curve.tic_id, "sector": curve.sector,
        "t_start": float(time[0]), "t_end": float(time[-1]), "span_days": float(time[-1] - time[0]),
        "n_cadences": int(len(curve)), "n_valid": int(len(time)), "valid_fraction": len(time) / len(curve),
        "max_gap_days": float(gaps.max()), "n_gaps_over_2h": int((gaps > 2 / 24).sum()),
        "scatter_ppm_2min": 1e6 * robust_std(np.diff(flux)) / np.sqrt(2),
        "variability_ppm": 1e6 * robust_std(flux - detrended),   # size of what detrending removed
        **noise,
    }


