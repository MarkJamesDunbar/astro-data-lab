"""Evidence reports: measurements of the data, written to docs/evidence/ as Markdown.

    lab audit                     write every report
    lab audit <report name> ...   write only the named reports (names are in REPORTS below)

Every report starts with what produced it: the command, the code version and the data
versions. Claims about the data in docs/DATA.md and docs/adr/ link to these reports.
To add a report: write a function that returns Markdown lines and add it to REPORTS.
"""
from __future__ import annotations

import dataclasses
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from astro_data_lab import recipe_settings_and_loading as recipes
from astro_data_lab.data.catalogue_signal_labels import load_labels
from astro_data_lab.data.curve_selection_and_labelling import (
    label_curves, select_curves, why_each_signal_counts_or_not,
)
from astro_data_lab.data.light_curve_download_and_storage import (
    curve_path, data_folder, is_on_disk, load_index, read_curve,
)
from astro_data_lab.data.preprocessing_steps_and_batching import (
    average_into_bins, build_preprocessing, choose_readings, make_batches, relative_to_median,
    robust_scatter, subtract_running_median,
)

EVIDENCE_FOLDER = Path(__file__).resolve().parents[3] / "docs" / "evidence"
PLANET_LIKE = ["PC", "CP", "KP"]
TRANSIT_LABELS = "sectors_01_32_transit_labels"
REPRESENTATIVE_SAMPLE = "sectors_01_32_five_percent_of_stars_unlabelled"
WORKERS = 10


# ---------------------------------------------------------------- writing reports

def write_reports(names: list[str], sample_size: int = 400) -> None:
    unknown = set(names) - set(REPORTS)
    if unknown:
        raise ValueError(f"unknown report {sorted(unknown)}; available: {sorted(REPORTS)}")
    from astro_data_lab.training.training_loop_and_run_records import describe_code_and_data_versions

    versions = describe_code_and_data_versions()
    labels_summary = json.loads((data_folder() / "labels.json").read_text())
    today = time.strftime("%Y-%m-%d", time.gmtime())
    EVIDENCE_FOLDER.mkdir(parents=True, exist_ok=True)
    for name in names or list(REPORTS):
        title, make_report = REPORTS[name]
        print(f"writing {name} ...", flush=True)
        header = [
            f"# {title}",
            "",
            f"- Written {time.strftime('%Y-%m-%d %H:%M', time.gmtime())} UTC by `lab audit {name} --sample {sample_size}`.",
            f"- Code: commit `{versions['git_commit'][:10]}`, uncommitted changes: {versions['uncommitted_changes']}.",
            f"- Data: index `{versions['index_sha256'][:12]}`, label table `{versions['labels_sha256'][:12]}`, "
            f"catalogue snapshots {labels_summary['catalogue_snapshots']['toi'].removesuffix('.parquet')}.",
            "",
        ]
        path = EVIDENCE_FOLDER / f"{today}_{name}.md"
        path.write_text("\n".join(header + make_report(sample_size)) + "\n")
        print(f"  -> {path}", flush=True)


def markdown_table(table: pd.DataFrame) -> list[str]:
    lines = ["| " + " | ".join(str(column) for column in table.columns) + " |",
             "|" + "---|" * len(table.columns)]
    for row in table.itertuples(index=False):
        lines.append("| " + " | ".join(format_cell(value) for value in row) + " |")
    return lines + [""]


def format_cell(value) -> str:
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return ""
        if abs(value) >= 1000:
            return f"{value:,.0f}"
        if abs(value) >= 10:
            return f"{value:.1f}"
        return f"{value:.3g}"
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    return str(value)


def percent(part: float, whole: float) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "n/a"


def representative_curves_on_disk(sample_size: int) -> pd.DataFrame:
    """A seeded sample of curves on disk from the fixed 5% of stars, which spans every sector."""
    curves = select_curves(recipes.load_curve_selection(REPRESENTATIVE_SAMPLE))
    curves = curves[is_on_disk(curves)]
    return curves.sample(min(sample_size, len(curves)), random_state=0)


def for_each_curve(function, curves: pd.DataFrame, *extra) -> list:
    """Run function((sector, tic_id, *extra)) for every curve, in parallel."""
    jobs = [(sector, tic_id, *extra) for sector, tic_id in zip(curves.sector.tolist(), curves.tic_id.tolist())]
    with ProcessPoolExecutor(WORKERS) as pool:
        return list(pool.map(function, jobs, chunksize=8))


# ---------------------------------------------------------------- 1. what data exists

def describe_one_curve(job) -> dict:
    sector, tic_id = job
    curve = read_curve(sector, tic_id, columns=["time", "flux", "quality"])
    usable = np.isfinite(curve.flux) & np.isfinite(curve.time) & (curve.quality == 0)
    usable_times = curve.time[usable]
    return {"readings": len(curve.time), "usable readings": int(usable.sum()),
            "days from first to last usable reading": float(usable_times[-1] - usable_times[0]),
            "days of usable readings": usable.sum() * 2 / 1440,
            "largest gap (days)": float(np.diff(usable_times).max())}


def what_data_exists(sample_size: int) -> list[str]:
    index = load_index()
    on_disk = is_on_disk(index)
    sectors_per_star = index.groupby("tic_id").size()
    some_on_disk = index[on_disk].sample(min(2000, int(on_disk.sum())), random_state=0)
    file_sizes = [os.path.getsize(curve_path(row.sector, row.tic_id)) for row in some_on_disk.itertuples()]
    megabytes_per_curve = np.mean(file_sizes) / 1e6
    lines = [
        f"- MAST holds **{len(index):,} two-minute light curves** of **{index.tic_id.nunique():,} stars** "
        f"in sectors {index.sector.min()} to {index.sector.max()}.",
        f"- **{int(on_disk.sum()):,}** are on disk ({percent(on_disk.sum(), len(index))}), at about {megabytes_per_curve:.2f} MB each.",
        f"- Stars by split: {index.drop_duplicates('tic_id').split.value_counts().to_dict()}.",
        "", "## Sectors per star", "",
    ]
    groups = pd.cut(sectors_per_star, [0, 1, 2, 5, 12, 99], labels=["1", "2", "3 to 5", "6 to 12", "13 or more"])
    per_star = groups.value_counts().sort_index().rename_axis("sectors held").reset_index(name="stars")
    per_star["share of stars"] = [percent(stars, len(sectors_per_star)) for stars in per_star.stars]
    lines += markdown_table(per_star)

    labels = load_labels()
    lines += ["## Catalogued signals on these stars", ""]
    by_disposition = labels.groupby("disposition").agg(signals=("signal", "nunique"), stars=("tic_id", "nunique"),
                                                       curves=("sector", "size")).reset_index()
    lines += markdown_table(by_disposition.sort_values("curves", ascending=False))
    lines += ["PC planet candidate, CP confirmed planet, KP known planet, APC ambiguous candidate, FP false positive, "
              "FA false alarm, EB eclipsing binary, HOST confirmed-planet host with no TOI.", ""]

    sample = representative_curves_on_disk(sample_size)
    described = pd.DataFrame(for_each_curve(describe_one_curve, sample))
    quantiles = described.quantile([0.05, 0.5, 0.95]).T.reset_index()
    quantiles.columns = ["per curve", "5% of curves below", "median", "95% of curves below"]
    lines += [f"## What one curve holds ({len(sample)} curves, {sample.sector.nunique()} sectors)", ""]
    return lines + markdown_table(quantiles)


# ---------------------------------------------------------------- 2. orbit lengths

def orbit_lengths_one_sector_can_catch(sample_size: int) -> list[str]:
    labels = load_labels()
    rows = labels[labels.disposition.isin(PLANET_LIKE) & (labels.status == "checked")].copy()
    signals = rows.drop_duplicates("signal")
    lines = [f"Planet-like signals (PC, CP, KP) on stars we hold: **{len(signals):,} signals**, "
             f"**{len(rows):,} curve-signal pairs**. Each pair was measured: how many of the signal's "
             "transits land on real readings in that sector.", "",
             "## Catalogued periods, durations and depths", ""]
    quantiles = signals[["period_days", "duration_hours", "depth_ppm"]].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).T
    quantiles.columns = ["5%", "25%", "median", "75%", "95%"]
    lines += markdown_table(quantiles.rename_axis("quantity").reset_index())
    lines += [f"- Shorter than one 10-minute bin: {percent((signals.duration_hours < 1 / 6).sum(), len(signals))} of signals.",
              f"- Shorter than one hour (6 bins): {percent((signals.duration_hours < 1).sum(), len(signals))}.",
              f"- Shorter than one 160-minute token: {percent((signals.duration_hours < 160 / 60).sum(), len(signals))}.",
              f"- No period recorded (a single transit): {percent(signals.period_days.isna().sum(), len(signals))}.", "",
              "## Transits actually seen in one sector, by period", ""]
    edges = [0, 5, 10, 13.5, 27, 1e6]
    names = ["under 5 days", "5 to 10 days", "10 to 13.5 days", "13.5 to 27 days", "over 27 days"]
    rows["period"] = pd.cut(rows.period_days, edges, labels=names).cat.add_categories("no period").fillna("no period")
    table = []
    for period, pairs in rows.groupby("period", observed=True):
        best_per_signal = pairs.groupby("signal").transits_seen.max()
        table.append({"period": period, "signals": pairs.signal.nunique(), "curve-signal pairs": len(pairs),
                      "pairs with no transit seen": percent((pairs.transits_seen == 0).sum(), len(pairs)),
                      "pairs with exactly 1": percent((pairs.transits_seen == 1).sum(), len(pairs)),
                      "pairs with 2 or more": percent((pairs.transits_seen >= 2).sum(), len(pairs)),
                      "signals with 2 or more in some sector": percent((best_per_signal >= 2).sum(), len(best_per_signal))})
    lines += markdown_table(pd.DataFrame(table))
    seen = rows.transits_seen
    lines += [f"Over all pairs: no transit seen {percent((seen == 0).sum(), len(rows))}, exactly one "
              f"{percent((seen == 1).sum(), len(rows))}, two or more {percent((seen >= 2).sum(), len(rows))}.", "",
              "Limit of this table: these signals were found by TESS in windows like these, so the catalogue "
              "under-represents long periods. It shows what one sector catches among known signals, not among all planets."]
    return lines


# ---------------------------------------------------------------- 3. transit labels

def transit_labels_and_their_limits(sample_size: int) -> list[str]:
    selection = recipes.load_curve_selection(TRANSIT_LABELS)
    labelled = label_curves(selection)
    signals = load_labels()
    positive_rows = signals[why_each_signal_counts_or_not(signals, selection) == "positive"]
    positives = labelled[labelled.label == 1]
    lines = [f"Curve selection `{TRANSIT_LABELS}`: {dataclasses.asdict(selection)}", "",
             f"- Positive curves: **{len(positives):,}** on **{positives.tic_id.nunique():,} stars**.",
             f"- By split: {positives.split.value_counts().to_dict()} curves; "
             f"{positives.groupby('split').tic_id.nunique().to_dict()} stars.",
             f"- By disposition of the signal: {positive_rows.disposition.value_counts().to_dict()}. "
             "PC is an unconfirmed candidate.",
             f"- Positive curves holding more than one positive signal: {int((positives.n_signals > 1).sum())}.",
             f"- Negative curves (uncatalogued stars): {int((labelled.label == 0).sum()):,}. "
             f"Of these, {percent(((labelled.label == 0) & (labelled.sector > 26)).sum(), (labelled.label == 0).sum())} "
             "are in sectors 27 and later, which the eclipsing-binary catalogue does not cover.",
             f"- Left out (label -1): {int((labelled.label == -1).sum()):,} curves, each with a reason.", "",
             "## Why curves were left out", ""]
    reasons = labelled[labelled.label == -1].reason.value_counts().head(12).rename_axis("reason").reset_index(name="curves")
    lines += markdown_table(reasons)

    lines += ["## How the positive count moves with the thresholds", ""]
    variants = [("as in the recipe", {}), ("min_predicted_snr 5", {"min_predicted_snr": 5.0}),
                ("min_predicted_snr 10", {"min_predicted_snr": 10.0}), ("min_measured_snr 2", {"min_measured_snr": 2.0}),
                ("min_measured_snr 5", {"min_measured_snr": 5.0}), ("min_transits_seen 2", {"min_transits_seen": 2}),
                ("min_transits_seen 3", {"min_transits_seen": 3}), ("max_period_days 13.5", {"max_period_days": 13.5}),
                ("confirmed and known planets only", {"dispositions": ["CP", "KP"]})]
    table = []
    for name, changes in variants:
        variant = dataclasses.replace(selection, **changes)
        rows = signals[why_each_signal_counts_or_not(signals, variant) == "positive"]
        curves = rows.drop_duplicates(["sector", "tic_id"])
        table.append({"rule": name, "positive curves": len(curves), "stars": curves.tic_id.nunique(),
                      "validation curves": int((curves.split == "validation").sum()),
                      "test curves": int((curves.split == "test").sum())})
    lines += markdown_table(pd.DataFrame(table))

    binary_stars = set(signals[signals.disposition == "EB"].tic_id)
    planet_stars = set(signals[signals.disposition.isin(PLANET_LIKE)].tic_id)
    lines += [f"- Stars listed both as an eclipsing binary and with a planet-like TOI: {len(binary_stars & planet_stars)}.",
              f"- Eclipsing-binary stars held: {len(binary_stars):,}; stars with a planet-like TOI held: {len(planet_stars):,}."]
    return lines


# ---------------------------------------------------------------- 4. how clean the negatives are

def time_of_deepest_dip(job) -> dict:
    """Where the deepest 30-minute bin of the detrended curve falls, and whether it sits beside a gap."""
    sector, tic_id = job
    try:
        time_, flux = relative_to_median(*choose_readings(read_curve(sector, tic_id, ["time", "flux", "quality"])))
        time_, detrended = subtract_running_median(time_, flux)
    except ValueError:
        return {"btjd": np.nan, "beside_a_gap": False, "depth_in_scatters": np.nan}
    bins = int(np.ceil((time_[-1] - time_[0]) * 48)) + 1
    centres, averages = average_into_bins(time_, detrended, minutes=30, bins=bins)
    deepest = int(np.nanargmin(averages))
    neighbours = averages[max(0, deepest - 2):deepest + 3]
    return {"btjd": float(centres[deepest]), "beside_a_gap": bool(np.isnan(neighbours).any()),
            "depth_in_scatters": float(-averages[deepest] / robust_scatter(averages))}


def how_clean_are_the_negatives(sample_size: int) -> list[str]:
    from astro_data_lab.training.evaluation_metrics_and_baselines import box_least_squares_scores

    labelled = label_curves(recipes.load_curve_selection(TRANSIT_LABELS))
    labelled = labelled[is_on_disk(labelled)]
    negatives = labelled[labelled.label == 0].sample(sample_size, random_state=0)
    positives = labelled[labelled.label == 1].sample(sample_size, random_state=0)
    negative_scores = box_least_squares_scores(negatives, WORKERS)
    positive_scores = box_least_squares_scores(positives, WORKERS)
    lines = ["A negative is a curve of a star in no catalogue. That does not prove it is empty. Here a classical "
             f"transit search (Box Least Squares, periods 0.5 to 14 days) is run on {sample_size} negatives and "
             f"{sample_size} positives on disk, and the strength of its best signal is compared.", "",
             "## Box Least Squares signal strength (fitted depth / its uncertainty)", ""]
    table = []
    for threshold in (7.1, 10, 15, 20, float(np.nanmedian(positive_scores))):
        table.append({"signal strength above": round(threshold, 1),
                      "share of positives": percent((positive_scores > threshold).sum(), len(positives)),
                      "share of negatives": percent((negative_scores > threshold).sum(), len(negatives))})
    table[-1]["signal strength above"] = f"{table[-1]['signal strength above']} (the median positive)"
    lines += markdown_table(pd.DataFrame(table))
    lines += ["A negative above the median positive is either an uncatalogued eclipse or transit, or an artefact "
              "that looks like one. Either way it is a label the model is told is empty.", ""]

    sector = int(labelled[labelled.label == 0].sector.value_counts().idxmax())
    in_one_sector = labelled[(labelled.label == 0) & (labelled.sector == sector)]
    in_one_sector = in_one_sector.sample(min(4 * sample_size, len(in_one_sector)), random_state=0)
    dips = pd.DataFrame(for_each_curve(time_of_deepest_dip, in_one_sector)).dropna()
    window = (np.floor(dips.btjd * 4) / 4).map("{:.2f}".format)      # 6-hour windows
    commonest = window.value_counts().head(5).rename_axis("6-hour window starting at BTJD").reset_index(name="curves")
    commonest["share of curves"] = [percent(curves, len(dips)) for curves in commonest.curves]
    expected = 0.25 / (dips.btjd.max() - dips.btjd.min())
    lines += [f"## When the deepest dip falls: {len(dips):,} unrelated negative stars in sector {sector}", "",
              f"If dips were astrophysical they would fall at unrelated times: about {100 * expected:.1f}% of curves "
              "in any 6-hour window. Windows holding far more than that are instrument or processing artefacts.", ""]
    lines += markdown_table(commonest)
    lines += [f"- Deepest dip sits beside a gap in the data: {percent(dips.beside_a_gap.sum(), len(dips))} of curves.",
              f"- Median depth of the deepest 30-minute dip: {dips.depth_in_scatters.median():.1f} times the scatter."]
    return lines


# ---------------------------------------------------------------- 5. preprocessing

def describe_preprocessing_of_one_curve(job) -> dict | None:
    sector, tic_id, recipe_name = job
    recipe = recipes.load_input_representation(recipe_name)
    clip_settings = [settings for step in recipe.steps if isinstance(step, dict) for name, settings in step.items()
                     if name == "clip"]
    try:
        curve = read_curve(sector, tic_id, columns=["time", "flux", "sap_flux", "quality"])
        time_, flux = relative_to_median(*choose_readings(curve, **recipe.readings))
        model_input = build_preprocessing(recipe)(curve)
    except ValueError:
        return None
    _, detrended = subtract_running_median(time_, flux, clip_upward_sigma=None)
    has_data = np.isfinite(model_input)
    token_means = np.array([np.nanmean(token) if np.isfinite(token).any() else np.nan
                            for token in model_input.reshape(-1, 16)])
    result = {"readings dropped (%)": 100 * (1 - len(time_) / len(curve.time)),
              "bins with data (%)": 100 * has_data.mean(),
              "slow variability (ppm)": 1e6 * robust_scatter(flux - detrended),
              "2-minute noise (ppm)": 1e6 * robust_scatter(np.diff(flux)) / np.sqrt(2)}
    if clip_settings:
        result["bins at the lower clip (%)"] = 100 * (model_input[has_data] <= clip_settings[0]["lowest"]).mean()
        result["bins at the upper clip (%)"] = 100 * (model_input[has_data] >= clip_settings[0]["highest"]).mean()
    for tokens_apart in (1, 3, 9):
        first, second = token_means[:-tokens_apart], token_means[tokens_apart:]
        both = np.isfinite(first) & np.isfinite(second)
        hours = tokens_apart * 160 / 60
        result[f"correlation between tokens {hours:.0f} h apart"] = float(np.corrcoef(first[both], second[both])[0, 1])
    return result


def what_each_input_representation_keeps(sample_size: int) -> list[str]:
    sample = representative_curves_on_disk(sample_size)
    lines = [f"Measured on {len(sample)} curves from {sample.sector.nunique()} sectors. Medians over curves.", "",
             "The first four rows describe the curves themselves. The correlation rows say how predictable the "
             "model input is: the correlation between the mean of one 160-minute token and a token some hours "
             "away. Near 0 means white noise, which a model that rebuilds hidden tokens cannot learn from.", ""]
    columns = {}
    for path in sorted(recipes.INPUT_REPRESENTATIONS_FOLDER.glob("*.yaml")):
        described = [row for row in for_each_curve(describe_preprocessing_of_one_curve, sample, path.stem) if row]
        described = pd.DataFrame(described)
        column = described.median()
        for name in described.columns:
            if name.startswith("correlation"):      # the most variable tenth of stars is where structure lives
                column[f"{name}, exceeded by 10% of curves"] = described[name].quantile(0.9)
        column["curves rejected (%)"] = 100 * (1 - len(described) / len(sample))
        columns[path.stem] = column
    table = pd.DataFrame(columns).rename_axis("median per curve").reset_index()
    return lines + markdown_table(table)


# ---------------------------------------------------------------- 6. reading speed

def megabytes_read_from_disk() -> float:
    """Megabytes read so far from the disk partition that holds the data folder (Linux counters)."""
    device = os.stat(data_folder()).st_dev
    for line in open("/proc/diskstats"):
        fields = line.split()
        if (int(fields[0]), int(fields[1])) == (os.major(device), os.minor(device)):
            return int(fields[5]) * 512 / 1e6
    return float("nan")


def how_fast_curves_reach_the_model(sample_size: int) -> list[str]:
    curves = representative_curves_on_disk(16 * sample_size)
    one_file = pq.ParquetFile(curve_path(curves.sector.iloc[0], curves.tic_id.iloc[0])).metadata
    kilobytes = {one_file.row_group(0).column(i).path_in_schema:
                 sum(one_file.row_group(g).column(i).total_compressed_size for g in range(one_file.num_row_groups)) / 1e3
                 for i in range(one_file.num_columns)}
    lines = [f"- One stored curve, kB per column: { {name: round(size) for name, size in kilobytes.items()} }. "
             f"Preprocessing reads time, flux and quality: {kilobytes['time'] + kilobytes['flux'] + kilobytes['quality']:.0f} "
             f"of {sum(kilobytes.values()):.0f} kB.", "",
             f"## Curves per second through the batch loader ({len(curves):,} curves, worker start-up included)", ""]
    table = []
    for path in sorted(recipes.INPUT_REPRESENTATIONS_FOLDER.glob("*.yaml")):
        recipe = recipes.load_input_representation(path.stem)
        for workers in (4, WORKERS):
            for attempt in ("first pass", "second pass"):
                read_before, started = megabytes_read_from_disk(), time.perf_counter()
                count = sum(len(batch.labels) for batch in make_batches(curves, recipe, 64, workers))
                seconds = time.perf_counter() - started
                table.append({"input representation": path.stem, "workers": workers, "pass": attempt,
                              "curves per second": round(count / seconds),
                              "MB read from disk": round(megabytes_read_from_disk() - read_before)})
    lines += markdown_table(pd.DataFrame(table))
    lines += ["A second pass that reads almost nothing from disk is being served from memory.", "",
              "## Downloads so far (from download_log.jsonl)", ""]
    log = pd.DataFrame([json.loads(line) for line in (data_folder() / "download_log.jsonl").read_text().splitlines()])
    log = log[log.downloaded > 100]
    log["MB per second"] = log.received_bytes / log.seconds / 1e6
    log["curves per second"] = log.downloaded / log.seconds
    log["MB per curve"] = log.received_bytes / log.downloaded / 1e6
    return lines + markdown_table(log[["finished_utc", "downloaded", "failed", "simultaneous_downloads", "MB per second",
                                       "curves per second", "MB per curve"]])


REPORTS = {
    "what_data_exists": ("What data exists", what_data_exists),
    "orbit_lengths_one_sector_can_catch": ("Orbit lengths one sector can catch", orbit_lengths_one_sector_can_catch),
    "transit_labels_and_their_limits": ("Transit labels and their limits", transit_labels_and_their_limits),
    "how_clean_are_the_negatives": ("How clean are the negatives", how_clean_are_the_negatives),
    "what_each_input_representation_keeps": ("What each input representation keeps", what_each_input_representation_keeps),
    "how_fast_curves_reach_the_model": ("How fast curves reach the model", how_fast_curves_reach_the_model),
}
