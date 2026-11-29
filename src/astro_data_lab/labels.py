"""Labels: which curves actually show a catalogued transit, and which are usable negatives.

    transit_times(epoch, period, t_start, t_end)        -> mid-times of transits inside the window
    observed_transits(mid_times, duration_hours, time)  -> how many of them land on real data
    predicted_snr(depth_ppm, duration_hours, n, noise)  -> depth / noise_at_duration * sqrt(n)
    label_curves(curves, tois, confirmed, summaries)    -> curves + label, n_transits, snr, toi

A TOI is a catalogue entry about a *star*. The light curve of one sector may contain
zero of its transits (long period, or the transit falls in the downlink gap), or the
transit may be far too shallow to see in one sector. So "star has a planet TOI" is a
poor label for "this curve shows a transit". Instead:

    label  1  the curve contains >= `min_transits` observed transits of a PC/CP/KP TOI
              whose predicted single-sector SNR is >= `min_snr`, and the flux deficit
              measured at the known ephemeris is >= `min_measured_snr` standard errors
              (on real data, ~95% of curves passing the first test also pass this one)
    label  0  the star is in no catalogue (TOI of any disposition, confirmed planet,
              TESS eclipsing binary)
    label -1  everything else: catalogued stars whose curve fails the positive test
              (ambiguous), FP/FA/APC stars, known eclipsing binaries, and curves we
              could not measure

Negatives are still only *weak*: an uncatalogued star can host an undiscovered planet
or an eclipsing binary missed by the catalogues. `checks` (from `transit_check` via
`map_curves`) are needed only for curves of PC/CP/KP stars; other curves are labelled
from catalogues alone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from astro_data_lab.preprocessing import clean
from astro_data_lab.lightcurves import LightCurve

SPOC_DETECTION_SNR = 7.1  # the SPOC pipeline's multiple-event-statistic threshold for a TCE
POSITIVE_DISPOSITIONS = ("PC", "CP", "KP")


def transit_times(epoch: float, period: float, t_start: float, t_end: float) -> np.ndarray:
    """Mid-transit times in [t_start, t_end] for an ephemeris. NaN period = single known transit."""
    if not np.isfinite(epoch):
        return np.array([])
    if not np.isfinite(period) or period <= 0:
        return np.array([epoch]) if t_start <= epoch <= t_end else np.array([])
    first = np.ceil((t_start - epoch) / period)
    last = np.floor((t_end - epoch) / period)
    if last < first:
        return np.array([])
    return epoch + period * np.arange(first, last + 1)


def observed_transits(mid_times: np.ndarray, duration_hours: float, time: np.ndarray,
                      min_coverage: float = 0.5) -> int:
    """Count transits for which at least `min_coverage` of the in-transit window has readings."""
    if len(mid_times) == 0 or not np.isfinite(duration_hours) or duration_hours <= 0:
        return 0
    half = duration_hours / 48.0                       # half duration in days
    expected = max(1, int(round(duration_hours * 30)))  # 2-minute cadences in one transit
    count = 0
    for mid in mid_times:
        inside = np.count_nonzero((time >= mid - half) & (time <= mid + half))
        if inside >= min_coverage * expected:
            count += 1
    return count


def predicted_snr(depth_ppm: float, duration_hours: float, n_transits: int, noise_ppm_by_hours: dict) -> float:
    """Signal-to-noise of `n_transits` transits of `depth_ppm`, given the curve's noise at the
    nearest measured duration (noise_ppm_by_hours: {1: ..., 2: ..., ...} from curve_summary)."""
    if n_transits == 0 or not np.isfinite(depth_ppm) or depth_ppm <= 0:
        return 0.0
    hours = min(noise_ppm_by_hours, key=lambda h: abs(h - duration_hours))
    noise = noise_ppm_by_hours[hours] * np.sqrt(hours / max(duration_hours, 0.25))  # white-noise scaling
    if not np.isfinite(noise) or noise <= 0:
        return 0.0
    return float(depth_ppm / noise * np.sqrt(n_transits))


def transit_check(curve: LightCurve, tois: pd.DataFrame) -> dict:
    """For one curve and the TOIs of its star: best (highest SNR) TOI actually observed in it.

    Meant for `map_curves`; computes the noise itself so no separate summary is needed.
    """
    from astro_data_lab.preprocessing import bin_to_grid, detrend, robust_std

    time, flux = clean(curve)
    detrended = detrend(time, flux)
    noise = {}
    for hours in (1, 2, 3, 4, 6):
        binned = bin_to_grid(time, detrended, start=float(time[0]), bin_minutes=60 * hours,
                             length=int(np.ceil((time[-1] - time[0]) * 24 / hours)) + 1)
        noise[hours] = 1e6 * robust_std(binned)
    best = {"data_uri": curve.data_uri, "tic_id": curve.tic_id, "sector": curve.sector,
            "toi": None, "disposition": None, "n_transits_in_window": 0, "n_transits_observed": 0,
            "snr": 0.0, "measured_depth_ppm": np.nan, "measured_snr": np.nan,
            "depth_ppm": np.nan, "duration_hours": np.nan, "period_days": np.nan,
            "noise_ppm_2h": noise[2]}
    for toi in tois.loc[tois.tic_id == curve.tic_id].itertuples():
        mids = transit_times(toi.epoch_btjd, toi.period_days, float(time[0]), float(time[-1]))
        observed = observed_transits(mids, toi.duration_hours, time)
        snr = predicted_snr(toi.depth_ppm, toi.duration_hours, observed, noise)
        if snr > best["snr"] or best["toi"] is None:
            depth, depth_snr = measured_depth(time, detrended, mids, toi.duration_hours)
            best.update(toi=toi.toi, disposition=toi.disposition, n_transits_in_window=len(mids),
                        n_transits_observed=observed, snr=snr, measured_depth_ppm=depth,
                        measured_snr=depth_snr, depth_ppm=toi.depth_ppm,
                        duration_hours=toi.duration_hours, period_days=toi.period_days)
    return best


def measured_depth(time: np.ndarray, detrended: np.ndarray, mid_times: np.ndarray,
                   duration_hours: float) -> tuple[float, float]:
    """Mean flux deficit inside the central 80% of the predicted transits, in ppm, and
    that deficit divided by its standard error. Uses the *known* ephemeris, so it checks
    whether the catalogued transit is really present in this curve; it is not a search."""
    if len(mid_times) == 0 or not np.isfinite(duration_hours) or duration_hours <= 0:
        return np.nan, np.nan
    half = 0.8 * duration_hours / 48.0
    inside = np.zeros(len(time), bool)
    for mid in mid_times:
        inside |= np.abs(time - mid) < half
    if inside.sum() < 5 or (~inside).sum() < 100:
        return np.nan, np.nan
    deficit = detrended[~inside].mean() - detrended[inside].mean()
    error = detrended[~inside].std() * np.sqrt(1 / inside.sum() + 1 / (~inside).sum())
    return float(1e6 * deficit), float(deficit / error) if error > 0 else np.nan


def label_curves(curves: pd.DataFrame, tois: pd.DataFrame, confirmed: pd.DataFrame,
                 checks: pd.DataFrame, eclipsing_binaries: pd.DataFrame | None = None,
                 min_snr: float = SPOC_DETECTION_SNR, min_transits: int = 1,
                 min_measured_snr: float = 3.0) -> pd.DataFrame:
    """Attach `label` (1 / 0 / -1, see module docstring) and the transit check columns.

    `checks` is the output of `map_curves(curves_of_positive_stars, transit_check)`.
    """
    positive_stars = set(tois.loc[tois.disposition.isin(POSITIVE_DISPOSITIONS), "tic_id"])
    catalogued = set(tois.tic_id) | set(confirmed.tic_id)
    if eclipsing_binaries is not None:
        catalogued |= set(eclipsing_binaries.tic_id)
    out = curves.merge(checks.drop(columns=["tic_id", "sector"], errors="ignore"), on="data_uri", how="left")
    passes = (out.disposition.isin(POSITIVE_DISPOSITIONS) & (out.n_transits_observed >= min_transits)
              & (out.snr >= min_snr) & (out.measured_snr >= min_measured_snr))
    out["label"] = np.where(passes, 1, np.where(out.tic_id.isin(catalogued), -1, 0))
    missing_check = out.tic_id.isin(positive_stars) & out.snr.isna()
    out.loc[missing_check, "label"] = -1  # positive-star curve we could not measure: leave out
    return out


def write_labels(workers: int = 12) -> pd.DataFrame:
    """Run `transit_check` on every curve of a PC/CP/KP star, apply `label_curves`, and write one
    row per manifest curve to ASTRO_DATA_DIR/labels/verified.csv (what experiments train on).
    ~5k downloads the first time, then cached."""
    from astro_data_lab.dataset import map_curves
    from astro_data_lab.lightcurves import cache_dir
    from astro_data_lab.tables import load_confirmed_planets, load_curves, load_eclipsing_binaries, load_tois

    curves, tois = load_curves(), load_tois()
    candidates = curves[curves.tic_id.isin(tois.loc[tois.disposition.isin(POSITIVE_DISPOSITIONS), "tic_id"])]
    checks = map_curves(candidates, lambda lc: transit_check(lc, tois), workers=workers)
    labelled = label_curves(curves, tois, load_confirmed_planets(), checks, load_eclipsing_binaries())
    path = cache_dir().parent / "labels" / "verified.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    labelled.to_csv(path, index=False)
    print(f"{path}: {labelled.label.value_counts().to_dict()}", flush=True)
    return labelled
