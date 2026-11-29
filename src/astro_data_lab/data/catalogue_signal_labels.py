"""Labels: what the catalogues say about each star, checked against each of its curves.

    load_catalogues()          the latest snapshot of each catalogue (downloads one if there is none)
    catalogued_signals(...)    one row per catalogued signal, from all catalogues
    build_labels()             write labels.parquet: one row per curve and catalogued signal
    load_labels()              read it back

A catalogue entry describes a star. A training example is one sector of that star.
The catalogued transit may not fall in this sector, or may be too shallow to see in it.
So every signal is propagated into every curve of its star and measured there:

    transits_in_window   transits predicted between the curve's first and last reading
    transits_seen        of those, how many land on real readings
    predicted_snr        catalogue depth / this curve's noise at that duration x sqrt(transits_seen)
    measured_snr         the dip measured at the predicted times / its standard error

data/curve_selection_and_labelling.py turns these rows into a label per curve, by the rules in a recipe.
"""
from __future__ import annotations

import io
import json
import time as clock
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import requests

from astro_data_lab.data.light_curve_download_and_storage import data_folder, load_index, read_curve
from astro_data_lab.data.preprocessing_steps_and_batching import (
    choose_readings, noise_ppm, relative_to_median, subtract_running_median,
)

EXOPLANET_ARCHIVE = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
CATALOGUE_SOURCES = {
    # NASA Exoplanet Archive tables, as queries.
    "toi": "SELECT toi, tid, tfopwg_disp, pl_tranmid, pl_orbper, pl_trandurh, pl_trandep FROM toi",
    "confirmed_planets": "SELECT pl_name, hostname, tic_id FROM pscomppars",
    # Prsa et al. 2022: eclipsing binaries found in TESS 2-minute data. Covers sectors 1 to 26 only.
    "eclipsing_binaries": "https://archive.stsci.edu/hlsps/tess-ebs/hlsp_tess-ebs_tess_lcf-ffi_s0001-s0026_tess_v1.0_cat.csv",
}
NOISE_MEASURED_AT_HOURS = (1, 2, 3, 4, 6)
MEASUREMENT_COLUMNS = ["status", "transits_in_window", "transits_seen", "predicted_snr", "measured_depth_ppm",
                       "measured_snr", "noise_ppm_2h"]


# ---------------------------------------------------------------- catalogues

def load_catalogues(refresh: bool = False) -> dict[str, pd.DataFrame]:
    """The latest snapshot of each catalogue. Downloads a snapshot dated today if none exists, or on `refresh`."""
    catalogues = {}
    for name, source in CATALOGUE_SOURCES.items():
        folder = data_folder() / "catalogues" / name
        snapshots = sorted(folder.glob("*.parquet"))
        if refresh or not snapshots:
            snapshots.append(download_catalogue(name, source))
        latest = snapshots[-1]
        catalogues[name] = pd.read_parquet(latest)
        catalogues[name].attrs["snapshot"] = latest.name
    return catalogues


def download_catalogue(name: str, source: str):
    if source.startswith("http"):
        response = requests.get(source, timeout=(20, 300))
    else:
        response = requests.get(EXOPLANET_ARCHIVE, params={"query": source, "format": "csv"}, timeout=(20, 300))
    response.raise_for_status()
    table = pd.read_csv(io.BytesIO(response.content))
    if table.empty:
        raise RuntimeError(f"{name}: the source returned no rows")
    folder = data_folder() / "catalogues" / name
    folder.mkdir(parents=True, exist_ok=True)
    snapshot = folder / f"{clock.strftime('%Y-%m-%d', clock.gmtime())}.parquet"
    table.to_parquet(snapshot, index=False)
    print(f"{name}: {len(table):,} rows -> {snapshot}", flush=True)
    return snapshot


def catalogued_signals(catalogues: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per catalogued signal, in common columns.

    Columns: signal, tic_id, disposition, epoch_btjd, period_days, duration_hours, depth_ppm.
    Dispositions from the TOI list: PC planet candidate, CP confirmed planet, KP known planet,
    APC ambiguous candidate, FP false positive, FA false alarm. Added here: EB eclipsing binary,
    HOST a confirmed-planet host with no TOI (its planet may not transit, so nothing can be checked).
    """
    toi = catalogues["toi"]
    tois = pd.DataFrame({
        "signal": "TOI-" + toi.toi.map("{:.2f}".format),
        "tic_id": toi.tid,
        "disposition": toi.tfopwg_disp.fillna("NONE"),
        "epoch_btjd": toi.pl_tranmid - 2457000,
        "period_days": toi.pl_orbper.where(toi.pl_orbper > 0),   # 0 means only one transit is known
        "duration_hours": toi.pl_trandurh,
        "depth_ppm": toi.pl_trandep,
    })

    binary = catalogues["eclipsing_binaries"]
    binaries = pd.DataFrame({
        "signal": "EB-" + binary.tess_id.astype(str) + "." + binary.signal_id.astype(str),
        "tic_id": binary.tess_id,
        "disposition": "EB",
        "epoch_btjd": binary.bjd0,
        "period_days": binary.period,
        "duration_hours": binary.prim_width_pf * binary.period * 24,   # the width is a fraction of the orbit
        "depth_ppm": binary.prim_depth_pf * 1e6,
    })

    planets = catalogues["confirmed_planets"]
    host_ids = pd.to_numeric(planets.tic_id.astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    host_ids = sorted(set(host_ids.dropna().astype("int64")) - set(tois.tic_id))
    hosts = pd.DataFrame({
        "signal": [f"HOST-{tic_id}" for tic_id in host_ids],
        "tic_id": host_ids,
        "disposition": "HOST",
    })

    signals = pd.concat([tois, binaries, hosts], ignore_index=True)
    return signals.astype({"tic_id": "int64"})


# ---------------------------------------------------------------- one signal in one curve

def transit_times(epoch: float, period: float, first_time: float, last_time: float) -> np.ndarray:
    """Mid-transit times between first_time and last_time. No period means a single known transit."""
    if not np.isfinite(epoch):
        return np.array([])
    if not np.isfinite(period) or period <= 0:
        return np.array([epoch]) if first_time <= epoch <= last_time else np.array([])
    first_orbit = np.ceil((first_time - epoch) / period)
    last_orbit = np.floor((last_time - epoch) / period)
    return epoch + period * np.arange(first_orbit, last_orbit + 1)


def count_transits_seen(mid_times: np.ndarray, duration_hours: float, time: np.ndarray,
                        min_coverage: float = 0.5) -> int:
    """How many transits have readings over at least `min_coverage` of their duration."""
    if len(mid_times) == 0 or not np.isfinite(duration_hours) or duration_hours <= 0:
        return 0
    half_duration_days = duration_hours / 48.0
    readings_in_a_full_transit = max(1, int(round(duration_hours * 30)))   # one reading every 2 minutes
    seen = 0
    for mid_time in mid_times:
        readings = np.count_nonzero(np.abs(time - mid_time) <= half_duration_days)
        if readings >= min_coverage * readings_in_a_full_transit:
            seen += 1
    return seen


def predicted_snr(depth_ppm: float, duration_hours: float, transits_seen: int, noise_ppm_by_hours: dict) -> float:
    """Catalogue depth against the curve's noise: depth / noise at this duration x sqrt(transits seen).

    The noise is taken at the nearest measured duration and scaled as white noise.
    """
    if transits_seen == 0 or not np.isfinite(depth_ppm) or depth_ppm <= 0:
        return 0.0
    nearest_hours = min(noise_ppm_by_hours, key=lambda hours: abs(hours - duration_hours))
    noise = noise_ppm_by_hours[nearest_hours] * np.sqrt(nearest_hours / max(duration_hours, 0.25))
    if not np.isfinite(noise) or noise <= 0:
        return 0.0
    return float(depth_ppm / noise * np.sqrt(transits_seen))


def measured_depth(time: np.ndarray, detrended: np.ndarray, mid_times: np.ndarray,
                   duration_hours: float) -> tuple[float, float]:
    """(dip in ppm, dip / its standard error), measured in the central 80% of the predicted transits.

    This uses the catalogued times, so it tests whether the known signal is in this curve.
    It is not a search.
    """
    if len(mid_times) == 0 or not np.isfinite(duration_hours) or duration_hours <= 0:
        return np.nan, np.nan
    in_transit = np.zeros(len(time), dtype=bool)
    for mid_time in mid_times:
        in_transit |= np.abs(time - mid_time) < 0.8 * duration_hours / 48.0
    out_of_transit = ~in_transit
    if in_transit.sum() < 5 or out_of_transit.sum() < 100:
        return np.nan, np.nan
    dip = detrended[out_of_transit].mean() - detrended[in_transit].mean()
    standard_error = detrended[out_of_transit].std() * np.sqrt(1 / in_transit.sum() + 1 / out_of_transit.sum())
    if standard_error <= 0:
        return float(1e6 * dip), np.nan
    return float(1e6 * dip), float(dip / standard_error)


def measure_signals_in_curve(job: tuple[int, int, list[dict]]) -> list[dict]:
    """Measure every catalogued signal of one star in one of its curves. job = (sector, tic_id, signals)."""
    sector, tic_id, signals = job
    try:
        curve = read_curve(sector, tic_id, columns=["time", "flux", "quality"])
        time, flux = relative_to_median(*choose_readings(curve))
        time, detrended = subtract_running_median(time, flux)
    except FileNotFoundError:
        return [{"status": "not_on_disk"}] * len(signals)
    except ValueError:
        return [{"status": "unusable"}] * len(signals)

    noise_by_hours = {hours: noise_ppm(time, detrended, hours) for hours in NOISE_MEASURED_AT_HOURS}
    measurements = []
    for signal in signals:
        mid_times = transit_times(signal["epoch_btjd"], signal["period_days"], float(time[0]), float(time[-1]))
        seen = count_transits_seen(mid_times, signal["duration_hours"], time)
        depth_ppm, depth_snr = measured_depth(time, detrended, mid_times, signal["duration_hours"])
        measurements.append({
            "status": "checked",
            "transits_in_window": len(mid_times),
            "transits_seen": seen,
            "predicted_snr": predicted_snr(signal["depth_ppm"], signal["duration_hours"], seen, noise_by_hours),
            "measured_depth_ppm": depth_ppm,
            "measured_snr": depth_snr,
            "noise_ppm_2h": noise_by_hours[2],
        })
    return measurements


# ---------------------------------------------------------------- the label table

def build_labels(refresh_catalogues: bool = False, workers: int = 10) -> pd.DataFrame:
    """Write labels.parquet: every curve of every catalogued star x every signal of that star."""
    catalogues = load_catalogues(refresh_catalogues)
    signals = catalogued_signals(catalogues)
    index = load_index().drop(columns="filename")
    rows = index.merge(signals, on="tic_id").sort_values(["sector", "tic_id", "signal"], ignore_index=True)

    ephemeris_columns = ["epoch_btjd", "period_days", "duration_hours", "depth_ppm"]
    jobs = []
    for (sector, tic_id), signals_of_curve in rows.groupby(["sector", "tic_id"], sort=False):
        jobs.append((sector, tic_id, signals_of_curve[ephemeris_columns].to_dict("records")))
    print(f"{len(rows):,} curve-signal rows on {len(jobs):,} curves of {rows.tic_id.nunique():,} catalogued stars",
          flush=True)

    measurements = []
    with ProcessPoolExecutor(workers) as pool:
        for measurements_of_curve in pool.map(measure_signals_in_curve, jobs, chunksize=64):
            measurements.extend(measurements_of_curve)
    rows = pd.concat([rows, pd.DataFrame(measurements, columns=MEASUREMENT_COLUMNS)], axis=1)

    path = data_folder() / "labels.parquet"
    unfinished = path.with_suffix(".part")
    rows.to_parquet(unfinished, index=False)
    unfinished.replace(path)

    summary = {
        "built_utc": clock.strftime("%Y-%m-%d %H:%M", clock.gmtime()),
        "catalogue_snapshots": {name: table.attrs["snapshot"] for name, table in catalogues.items()},
        "rows": len(rows),
        "curves": len(jobs),
        "status": rows.status.value_counts().to_dict(),
    }
    (data_folder() / "labels.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    not_on_disk = summary["status"].get("not_on_disk", 0)
    if not_on_disk:
        print(f"{not_on_disk:,} rows could not be checked because the curve is not on disk. Run\n"
              "  lab download sectors_01_32_catalogued_stars_unlabelled\nthen `lab labels` again.")
    return rows


def load_labels() -> pd.DataFrame:
    path = data_folder() / "labels.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `lab labels` first")
    return pd.read_parquet(path)
