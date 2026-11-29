"""Read-only planning probe: label snapshot, catalogue tables, three cached curves.

Run from the repository root:  .venv/bin/python <this file>

Writes nothing, downloads nothing (cache .npz files are opened directly, so cache
recency is not touched) and opens the database in a read-only transaction without
applying schema.sql. This is a planning artefact; the plan replaces it with a
committed, recipe-driven audit command.
"""
from __future__ import annotations

import csv
import hashlib
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path.cwd()
sys.path.insert(0, str(REPO / "src"))
DATA = Path("/data/astro-data-lab")
LABELS = DATA / "labels" / "verified.csv"


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def label_snapshot() -> dict[str, dict]:
    section("A. label snapshot")
    stat = LABELS.stat()
    digest = hashlib.sha256()
    with LABELS.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    print("path:", LABELS)
    print("bytes:", stat.st_size, "| mtime UTC:", time.strftime("%Y-%m-%d %H:%M", time.gmtime(stat.st_mtime)))
    print("sha256:", digest.hexdigest())
    curves, stars, by_split, dispositions = Counter(), defaultdict(set), defaultdict(Counter), defaultdict(Counter)
    unexplained = Counter()
    examples: dict[str, dict] = {}
    with LABELS.open(newline="") as stream:
        reader = csv.DictReader(stream)
        print("columns:", ", ".join(reader.fieldnames or []))
        for row in reader:
            label = row["label"]
            curves[label] += 1
            stars[label].add(row["tic_id"])
            by_split[row["split"]][label] += 1
            if row["disposition"]:
                dispositions[label][row["disposition"]] += 1
            elif label == "-1":
                unexplained["label -1 with no TOI/disposition recorded"] += 1
            if label not in examples:
                cache = DATA / "lightcurves" / (hashlib.sha256(row["data_uri"].encode()).hexdigest()[:24] + ".npz")
                if cache.is_file():
                    examples[label] = {**row, "cache": cache}
    print("curves by label:", dict(curves))
    print("stars by label:", {key: len(value) for key, value in stars.items()})
    print("distinct stars:", len(set().union(*stars.values())))
    print("stars with both a label-1 curve and a label -1 curve:", len(stars["1"] & stars["-1"]))
    print("label by split:", {key: dict(value) for key, value in by_split.items()})
    print("dispositions by label:", {key: dict(value) for key, value in dispositions.items()})
    print(dict(unexplained))
    return examples


def database_facts() -> None:
    section("B. catalogue tables (read-only)")
    try:
        from dotenv import dotenv_values
        import psycopg  # noqa: F401

        values = dotenv_values(REPO / ".env")
        for key in ("PGHOST", "PGPORT", "PGDATABASE", "PGUSER", "ASTRO_DB_PASSWORD_FILE"):
            if values.get(key):
                os.environ.setdefault(key, values[key])
        from astro_data_lab.database import connect

        connection = connect()
    except Exception as error:  # planning probe: report and carry on
        print("database unavailable:", type(error).__name__)
        return
    queries = {
        "manifest: curves, stars, first sector, last sector":
            "SELECT count(*), count(DISTINCT tic_id), min(sector), max(sector) FROM mast_products WHERE tic_id IS NOT NULL",
        "manifest curves in sectors 27+ (outside the sectors 1-26 eclipsing-binary catalogue): curves, stars":
            "SELECT count(*), count(DISTINCT tic_id) FROM mast_products WHERE sector > 26",
        "all TOIs: disposition, signals, stars":
            "SELECT coalesce(disposition, '(none)'), count(*), count(DISTINCT tic_id) FROM tess_objects_of_interest "
            "GROUP BY 1 ORDER BY 2 DESC",
        "TOIs on manifest stars: disposition, signals, stars":
            "SELECT coalesce(disposition, '(none)'), count(*), count(DISTINCT t.tic_id) FROM tess_objects_of_interest t "
            "WHERE EXISTS (SELECT 1 FROM mast_products m WHERE m.tic_id = t.tic_id) GROUP BY 1 ORDER BY 2 DESC",
        "manifest stars by number of PC/CP/KP TOIs: n_signals, stars":
            "SELECT n, count(*) FROM (SELECT t.tic_id, count(*) AS n FROM tess_objects_of_interest t "
            "WHERE t.disposition IN ('PC','CP','KP') AND EXISTS (SELECT 1 FROM mast_products m WHERE m.tic_id = t.tic_id) "
            "GROUP BY 1) s GROUP BY 1 ORDER BY 1",
        "PC/CP/KP TOIs on manifest stars with no period (single transit)":
            "SELECT count(*) FROM tess_objects_of_interest t WHERE t.disposition IN ('PC','CP','KP') "
            "AND (t.period_days IS NULL OR t.period_days = 0) "
            "AND EXISTS (SELECT 1 FROM mast_products m WHERE m.tic_id = t.tic_id)",
        "eclipsing binaries: signals, stars, stars in manifest":
            "SELECT count(*), count(DISTINCT e.tic_id), count(DISTINCT m.tic_id) FROM tess_eclipsing_binaries e "
            "LEFT JOIN (SELECT DISTINCT tic_id FROM mast_products) m ON m.tic_id = e.tic_id",
        "eclipsing-binary stars that also carry a TOI: disposition, stars":
            "SELECT coalesce(t.disposition, '(none)'), count(DISTINCT t.tic_id) FROM tess_objects_of_interest t "
            "WHERE EXISTS (SELECT 1 FROM tess_eclipsing_binaries e WHERE e.tic_id = t.tic_id) GROUP BY 1 ORDER BY 2 DESC",
        "confirmed planets on manifest stars: planets, stars, stars with no TOI":
            "SELECT count(*), count(DISTINCT c.tic_id), count(DISTINCT c.tic_id) FILTER (WHERE NOT EXISTS "
            "(SELECT 1 FROM tess_objects_of_interest t WHERE t.tic_id = c.tic_id)) FROM confirmed_planets c "
            "WHERE EXISTS (SELECT 1 FROM mast_products m WHERE m.tic_id = c.tic_id)",
        "last completed catalogue sync: catalogue, finished":
            "SELECT catalogue, max(finished_at)::text FROM catalogue_sync_runs WHERE status = 'completed' GROUP BY 1 ORDER BY 1",
        "TOI disposition changes logged since the label snapshot (2026-11-05 23:27 UTC)":
            "SELECT count(*) FROM catalogue_change_events WHERE catalogue = 'tess_candidates' "
            "AND change_type = 'disposition_changed' AND detected_at > '2026-11-05 23:27+00'",
    }
    try:
        connection.read_only = True
        for title, sql in queries.items():
            try:
                rows = connection.execute(sql).fetchall()
            except Exception as error:
                connection.rollback()
                print(f"{title}: FAILED {type(error).__name__}")
                continue
            print(f"{title}:")
            for row in rows:
                print("   ", " | ".join(str(value) for value in row))
    finally:
        connection.rollback()
        connection.close()


def curve_excerpts(examples: dict[str, dict]) -> None:
    section("C. three cached curves to follow (first cached row of each label, file order)")
    from astro_data_lab.lightcurves import LightCurve
    from astro_data_lab.preprocessing import bin_to_grid, clean, curve_summary, detrend

    for label in ("1", "-1", "0"):
        row = examples.get(label)
        if row is None:
            print(f"label {label}: no cached example")
            continue
        with np.load(row["cache"], allow_pickle=False) as saved:
            arrays = {key: saved[key] for key in saved.files}
        curve = LightCurve(data_uri=row["data_uri"], tic_id=int(arrays.pop("tic_id")),
                           sector=int(arrays.pop("sector")), **arrays)
        print(f"\nlabel {label}: TIC {curve.tic_id} sector {curve.sector} | TOI {row['toi'] or '-'} "
              f"{row['disposition'] or '-'} | file {row['data_uri'].rsplit('/', 1)[-1]}")
        flagged = curve.quality != 0
        print(f"  cadences {len(curve)} | finite PDCSAP {int(np.isfinite(curve.flux).sum())} | "
              f"flagged {int(flagged.sum())} | flagged but finite PDCSAP (dropped by quality == 0) "
              f"{int((flagged & np.isfinite(curve.flux)).sum())} | finite SAP {int(np.isfinite(curve.sap_flux).sum())}")
        print("  quality values (value: cadences):", dict(Counter(curve.quality[flagged].tolist()).most_common(6)))
        summary = curve_summary(curve)
        print("  summary:", {key: round(value, 3) if isinstance(value, float) else value
                             for key, value in summary.items() if key not in ("data_uri", "tic_id", "sector")})
        if row["toi"]:
            print("  catalogue + check:", {key: row[key] for key in (
                "period_days", "duration_hours", "depth_ppm", "n_transits_in_window", "n_transits_observed",
                "snr", "measured_depth_ppm", "measured_snr", "noise_ppm_2h")})
        time_, flux = clean(curve)
        detrended = detrend(time_, flux)
        start = float(time_[0])
        half_hour = bin_to_grid(time_, detrended, start=start, bin_minutes=30,
                                length=int(np.ceil((time_[-1] - start) * 48)) + 1)
        centre = int(np.nanargmin(half_hour))
        print(f"  deepest 30-minute bin: BTJD {start + (centre + 0.5) / 48:.3f}, {1e6 * half_hour[centre]:.0f} ppm")
        print("  30-minute bins around it (BTJD: ppm):")
        for index in range(max(0, centre - 5), min(len(half_hour), centre + 6)):
            print(f"    {start + (index + 0.5) / 48:.3f}: {1e6 * half_hour[index]:8.0f}")
        period = float(row["period_days"]) if row["period_days"] else float("nan")
        if np.isfinite(period) and period > 0:
            anchor = start + (centre + 0.5) / 48
            first = np.ceil((start - anchor) / period)
            print(f"  same phase every {period:.4f} d (anchored on the deepest bin; BTJD: ppm in that bin):")
            for cycle in np.arange(first, np.floor((time_[-1] - anchor) / period) + 1):
                index = int(round((anchor + cycle * period - start) * 48 - 0.5))
                value = half_hour[index] if 0 <= index < len(half_hour) else np.nan
                print(f"    {anchor + cycle * period:.3f}: " + ("gap" if not np.isfinite(value) else f"{1e6 * value:8.0f}"))


if __name__ == "__main__":
    print("probe run UTC:", time.strftime("%Y-%m-%d %H:%M", time.gmtime()))
    found = label_snapshot()
    database_facts()
    curve_excerpts(found)
