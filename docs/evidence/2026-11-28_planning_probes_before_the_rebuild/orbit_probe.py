"""Read-only planning probe: what orbit lengths can the data catch?

Run from the repository root:  .venv/bin/python -B <this file>

Reads the catalogue database (read-only transaction, schema not applied), the label
snapshot and a seeded sample of cached curves. Writes and downloads nothing.
"""
from __future__ import annotations

import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path.cwd()
sys.path.insert(0, str(REPO / "src"))
DATA = Path("/data/astro-data-lab")
PLANET_LIKE = ("PC", "CP", "KP")


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def quantiles(values: pd.Series, points=(0.05, 0.25, 0.5, 0.75, 0.95)) -> str:
    values = values.dropna()
    return ", ".join(f"p{int(100 * p)} {values.quantile(p):.2f}" for p in points) + f" (n {len(values)})"


def connect():
    from dotenv import dotenv_values

    for key, value in dotenv_values(REPO / ".env").items():
        if key.startswith("PG") or key == "ASTRO_DB_PASSWORD_FILE":
            os.environ.setdefault(key, value)
    from astro_data_lab.database import connect as connect_database

    connection = connect_database()
    connection.read_only = True
    return connection


def frame(connection, sql: str) -> pd.DataFrame:
    cursor = connection.execute(sql)
    return pd.DataFrame(cursor.fetchall(), columns=[column.name for column in cursor.description])


def window_from_cache(sample: int = 400) -> float:
    section("A. how long is one sector of usable data? (seeded sample of cached curves)")
    names = sorted(entry.name for entry in os.scandir(DATA / "lightcurves") if entry.name.endswith(".npz"))
    random.Random(0).shuffle(names)
    rows = []
    for name in names[:sample]:
        with np.load(DATA / "lightcurves" / name, allow_pickle=False) as saved:
            time_, flux, quality, sector = saved["time"], saved["flux"], saved["quality"], int(saved["sector"])
        keep = (quality == 0) & np.isfinite(flux) & np.isfinite(time_)
        good = time_[keep]
        if good.size < 100:
            continue
        gaps = np.diff(good)
        rows.append({"sector": sector, "cadences": len(time_), "valid": int(keep.sum()),
                     "span_days": float(good[-1] - good[0]), "largest_gap_days": float(gaps.max()),
                     "observed_days": float(keep.sum() * 2 / 1440),
                     "cadence_minutes": float(np.median(gaps) * 1440)})
    table = pd.DataFrame(rows)
    print("curves sampled:", len(table), "| sectors represented:", table.sector.nunique(),
          f"({table.sector.min()} to {table.sector.max()})")
    for column in ("span_days", "observed_days", "largest_gap_days", "cadence_minutes", "cadences"):
        print(f"  {column}: {quantiles(table[column])}")
    return float(table.span_days.median())


def catalogue_periods(connection, span: float) -> None:
    section("B. periods, durations and depths of known signals on stars we have curves for")
    tois = frame(connection, """
        SELECT t.toi_id, t.tic_id, t.disposition, NULLIF(t.period_days, 0) AS period_days, t.duration_hours, t.depth_ppm
        FROM tess_objects_of_interest t
        WHERE EXISTS (SELECT 1 FROM mast_products m WHERE m.tic_id = t.tic_id)""")
    planets = tois[tois.disposition.isin(PLANET_LIKE)]
    print(f"planet-like TOIs (PC, CP, KP) on manifest stars: {len(planets)} signals, {planets.tic_id.nunique()} stars")
    print("  period_days:", quantiles(planets.period_days))
    print("  duration_hours:", quantiles(planets.duration_hours))
    print("  depth_ppm:", quantiles(planets.depth_ppm))
    period = planets.period_days
    known = period.notna().sum()
    print(f"  one-sector window used below: {span:.1f} days (median usable span from A)")
    for label, mask in (
        (f"period <= {span / 3:.1f} d (3 or more transits fit in one sector)", period <= span / 3),
        (f"period <= {span / 2:.1f} d (2 or more transits fit)", period <= span / 2),
        (f"period between {span / 2:.1f} and {span:.1f} d (1 or 2 transits)", (period > span / 2) & (period <= span)),
        (f"period > {span:.1f} d (0 or 1 transit)", period > span),
        ("no period recorded (single transit)", period.isna()),
    ):
        print(f"    {label}: {int(mask.sum())} of {len(planets)} ({100 * mask.sum() / len(planets):.1f}%)")
    print(f"  signals with a period: {known}")
    duration = planets.duration_hours.dropna()
    for hours in (1, 2, 160 / 60, 4):
        print(f"    duration < {hours:.2f} h: {int((duration < hours).sum())} of {len(duration)} "
              f"({100 * (duration < hours).mean():.1f}%)")
    binaries = frame(connection, """
        SELECT e.tic_id, e.period_days FROM tess_eclipsing_binaries e
        WHERE EXISTS (SELECT 1 FROM mast_products m WHERE m.tic_id = e.tic_id)""")
    print(f"eclipsing binaries on manifest stars: {len(binaries)} signals; period_days: {quantiles(binaries.period_days)}")
    print(f"    period <= {span / 2:.1f} d: {100 * (binaries.period_days <= span / 2).mean():.1f}%")


def sector_coverage(connection) -> None:
    section("C. how many sectors do we hold per star? (longer baselines by joining sectors)")
    per_star = frame(connection, """
        WITH d AS (SELECT DISTINCT tic_id, sector FROM mast_products WHERE tic_id IS NOT NULL),
             g AS (SELECT tic_id, sector, sector - row_number() OVER (PARTITION BY tic_id ORDER BY sector) AS island FROM d),
             r AS (SELECT tic_id, island, count(*) AS run FROM g GROUP BY 1, 2)
        SELECT tic_id, sum(run)::int AS sectors, max(run)::int AS longest_run FROM r GROUP BY 1""")
    total = len(per_star)
    print("stars:", total, "| sector-curves:", int(per_star.sectors.sum()))
    for label, column in (("sectors held", "sectors"), ("longest run of consecutive sectors", "longest_run")):
        counts = per_star[column].value_counts().sort_index()
        text = ", ".join(f"{k}: {v}" for k, v in counts.items() if k <= 6)
        print(f"  stars by {label}: {text}, 7+: {int(counts[counts.index >= 7].sum())}")
        for at_least in (2, 3, 6, 12):
            share = (per_star[column] >= at_least).mean()
            print(f"    {at_least} or more: {int((per_star[column] >= at_least).sum())} stars ({100 * share:.1f}%)")
    planet_stars = frame(connection, "SELECT DISTINCT tic_id FROM tess_objects_of_interest WHERE disposition IN ('PC','CP','KP')")
    held = per_star[per_star.tic_id.isin(planet_stars.tic_id)]
    print(f"  stars with a planet-like TOI: {len(held)}; sectors held: {quantiles(held.sectors.astype(float))}")
    print(f"    with 2 or more consecutive sectors: {int((held.longest_run >= 2).sum())} ({100 * (held.longest_run >= 2).mean():.1f}%)")
    sizes = frame(connection, "SELECT sector, count(*) AS curves FROM mast_products WHERE tic_id IS NOT NULL GROUP BY 1 ORDER BY 1")
    print(f"  curves per sector: min {sizes.curves.min()}, median {int(sizes.curves.median())}, max {sizes.curves.max()}")
    print("  sector 1 and 32 counts (to compare with MAST file lists):",
          sizes.set_index("sector").curves.loc[[1, 32]].to_dict())


def transits_seen() -> None:
    section("D. transits actually seen per curve (label snapshot, planet-like TOIs only)")
    labels = pd.read_csv(DATA / "labels" / "verified.csv", usecols=[
        "tic_id", "disposition", "n_transits_in_window", "n_transits_observed", "period_days", "label", "snr"])
    curves = labels[labels.disposition.isin(PLANET_LIKE)]
    print("curves of a planet-like TOI that were checked:", len(curves), "| stars:", curves.tic_id.nunique())
    seen = curves.n_transits_observed.fillna(0).astype(int).clip(upper=4)
    names = {0: "0", 1: "1", 2: "2", 3: "3", 4: "4 or more"}
    for label_value, name in ((None, "all checked curves"), (1, "label 1 (verified positive)")):
        subset = seen if label_value is None else seen[curves.label == label_value]
        counts = subset.value_counts().sort_index()
        print(f"  {name}: " + ", ".join(f"{names[k]} transits: {v} ({100 * v / len(subset):.1f}%)" for k, v in counts.items()))
    positives = curves[curves.label == 1]
    print("  label 1 period_days:", quantiles(positives.period_days))
    for at_least in (2, 3):
        subset = positives[positives.n_transits_observed >= at_least]
        print(f"  label 1 curves with {at_least} or more transits seen: {len(subset)} curves on {subset.tic_id.nunique()} stars")


if __name__ == "__main__":
    print("probe run UTC:", time.strftime("%Y-%m-%d %H:%M", time.gmtime()))
    median_span = window_from_cache()
    with connect() as db:
        catalogue_periods(db, median_span)
        sector_coverage(db)
        db.rollback()
    transits_seen()
