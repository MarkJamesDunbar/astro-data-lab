"""Classical baseline: Box Least Squares (BLS) transit search on one curve.

    bls_search(curve) -> dict(depth_snr, sde, period_days, duration_hours, depth_ppm, t0)

Any learned detector must beat this. Two detection statistics are returned:
  depth_snr  fitted depth / its uncertainty at the best period (needs the per-bin noise,
             which we estimate robustly from the curve itself); grows with signal strength
  sde        best power in standard deviations above the periodogram mean (Kovacs et al.
             2002); scale-free but saturates for strong signals because their harmonics
             inflate the periodogram's spread
Run on the same detrended 10-minute binned data the model sees, so the comparison is
fair. Use with `map_curves(table, bls_search)`.
"""
from __future__ import annotations

import numpy as np
from astropy.timeseries import BoxLeastSquares

from astro_data_lab.lightcurves import LightCurve
from astro_data_lab.preprocessing import BIN_MINUTES, bin_to_grid, clean, detrend, robust_std

DURATIONS_HOURS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
MIN_PERIOD_DAYS = 0.5
MAX_PERIOD_DAYS = 14.0          # need >= 2 transits in a ~27-day sector


def bls_search(curve: LightCurve, min_period: float = MIN_PERIOD_DAYS,
               max_period: float = MAX_PERIOD_DAYS) -> dict:
    time, flux = clean(curve)
    grid = bin_to_grid(time, detrend(time, flux), start=float(time[0]))
    ok = np.isfinite(grid)
    t = float(time[0]) + (np.arange(len(grid)) + 0.5) * BIN_MINUTES / 1440
    t, y = t[ok], grid[ok]
    span = t[-1] - t[0]
    periods = np.exp(np.linspace(np.log(min_period), np.log(min(max_period, span / 2)), 4000))
    sigma = robust_std(y)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"Flat curve, BLS undefined: {curve.data_uri}")
    result = BoxLeastSquares(t, y, dy=np.full_like(y, sigma)).power(periods, np.asarray(DURATIONS_HOURS) / 24)
    power = np.asarray(result.power)
    best = int(np.nanargmax(power))
    sde = (power[best] - np.nanmean(power)) / np.nanstd(power)
    return {"data_uri": curve.data_uri, "tic_id": curve.tic_id, "sector": curve.sector,
            "depth_snr": float(result.depth_snr[best]), "sde": float(sde),
            "period_days": float(result.period[best]), "duration_hours": float(result.duration[best] * 24),
            "depth_ppm": float(1e6 * result.depth[best]), "t0": float(result.transit_time[best])}
