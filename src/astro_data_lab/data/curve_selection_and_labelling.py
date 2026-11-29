"""Curve selection: from a recipe in data/curve_selection_recipes/ to the curves a run uses.

    select_curves(selection)                  the curves a recipe names
    label_curves(selection)                   those curves + label, n_signals and reason
    curves_for_epoch(candidates, ...)         (training, validation) curves for one epoch
    curves_for_evaluation(candidates, ...)    the validation or test curves

Labels per curve, when the recipe has `task: transit`:
     1   a catalogued signal with an allowed disposition passes the recipe's thresholds
     0   the star is in no catalogue. A weak negative: an undetected signal is possible.
    -1   left out, with the reason (an eclipsing binary, a transit not in this sector, ...)

Only curves that are on disk are ever handed to training.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from astro_data_lab.data.catalogue_signal_labels import catalogued_signals, load_catalogues, load_labels
from astro_data_lab.data.light_curve_download_and_storage import is_on_disk, load_index


def select_curves(selection) -> pd.DataFrame:
    """The index rows a curve selection names: its sectors, its stars, its share of the stars."""
    index = load_index()
    selected = index[index.sector.between(selection.sectors[0], selection.sectors[1])]
    if selection.stars == "catalogued":
        catalogued_stars = catalogued_signals(load_catalogues()).tic_id
        selected = selected[selected.tic_id.isin(catalogued_stars)]
    if selection.fraction < 1:
        selected = selected[star_is_in_fraction(selected.tic_id, selection.fraction)]
    return selected.reset_index(drop=True)


def star_is_in_fraction(tic_ids: pd.Series, fraction: float) -> np.ndarray:
    """A repeatable pseudo-random share of the stars.

    Each star ID is scrambled into a number between 0 and 2^32; the star is kept if that
    number falls in the lowest `fraction`. So 0.05 is always the same stars, and they are
    a subset of the stars chosen by 0.2.
    """
    scrambled = tic_ids.to_numpy(np.uint64) * np.uint64(2654435761) % np.uint64(2**32)
    return scrambled < fraction * 2**32


def why_each_signal_counts_or_not(signals: pd.DataFrame, selection) -> pd.Series:
    """For each curve-signal row: "positive", or the first reason it does not make its curve a positive."""
    period_limit = selection.max_period_days or np.inf
    checks_in_order = [
        (signals.status != "checked", "not checked: " + signals.status.astype(str)),
        (signals.disposition == "EB", "eclipsing binary"),
        (signals.disposition == "HOST", "confirmed-planet host without a TOI"),
        (~signals.disposition.isin(selection.dispositions), "TOI disposition " + signals.disposition.astype(str)),
        (signals.transits_seen < selection.min_transits_seen, "too few transits in this sector"),
        (signals.period_days > period_limit, "period longer than the recipe allows"),
        (signals.predicted_snr < selection.min_predicted_snr, "too shallow for this curve's noise"),
        (~(signals.measured_snr >= selection.min_measured_snr), "dip not measured at the catalogued times"),
    ]
    verdict = pd.Series("positive", index=signals.index, dtype=object)
    for fails, reason in reversed(checks_in_order):   # reversed, so the first failing check wins
        verdict = verdict.mask(fails, reason)
    return verdict


def label_curves(selection) -> pd.DataFrame:
    """The selected curves with label (1 / 0 / -1), n_signals (positive signals in the curve) and reason."""
    selected = select_curves(selection)
    signals = load_labels()
    signals["verdict"] = why_each_signal_counts_or_not(signals, selection)

    catalogued_rows = []
    for (sector, tic_id), verdicts in signals.groupby(["sector", "tic_id"]).verdict:
        positive_signals = int((verdicts == "positive").sum())
        if positive_signals > 0:
            catalogued_rows.append((sector, tic_id, 1, positive_signals, "positive"))
        else:
            catalogued_rows.append((sector, tic_id, -1, 0, "; ".join(sorted(set(verdicts)))))
    catalogued = pd.DataFrame(catalogued_rows, columns=["sector", "tic_id", "label", "n_signals", "reason"])

    labelled = selected.merge(catalogued, on=["sector", "tic_id"], how="left")
    in_no_catalogue = labelled.label.isna()
    labelled.loc[in_no_catalogue, "label"] = 0
    labelled.loc[in_no_catalogue, "n_signals"] = 0
    labelled.loc[in_no_catalogue, "reason"] = "uncatalogued star"
    return labelled.astype({"label": int, "n_signals": int})


def candidate_curves(selection) -> pd.DataFrame:
    """Every curve a selection could use, labelled when the selection has a task."""
    if selection.task == "none":
        return select_curves(selection)
    return label_curves(selection)


def draw_negatives_like_positives(positives: pd.DataFrame, negatives: pd.DataFrame, per_positive: float,
                                  seed: int) -> pd.DataFrame:
    """Draw negatives sector by sector, in proportion to the positives in each sector.

    Sectors differ in their gaps and noise. If one sector supplied more negatives than
    positives, a model could score well by recognising the sector instead of the transit.
    """
    drawn = []
    for sector, positives_in_sector in positives.groupby("sector"):
        negatives_in_sector = negatives[negatives.sector == sector]
        wanted = round(per_positive * len(positives_in_sector))
        drawn.append(negatives_in_sector.sample(min(wanted, len(negatives_in_sector)), random_state=seed + int(sector)))
    if not drawn:
        return negatives.iloc[:0]
    return pd.concat(drawn)


def curves_for_evaluation(candidates: pd.DataFrame, selection, split: str, seed: int) -> pd.DataFrame:
    """The curves of one split that are on disk. The same curves every time.

    No task: a fixed sample of `validation_curves`. Transit: every positive, plus negatives.
    """
    pool = candidates[(candidates.split == split) & is_on_disk(candidates)]
    if selection.task == "none":
        return pool.sample(min(selection.validation_curves, len(pool)), random_state=seed).reset_index(drop=True)
    positives = pool[pool.label == 1]
    negatives = draw_negatives_like_positives(positives, pool[pool.label == 0],
                                              selection.validation_negatives_per_positive, seed)
    return pd.concat([positives, negatives], ignore_index=True)


def curves_for_epoch(candidates: pd.DataFrame, selection, epoch: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(training curves, validation curves, coverage) for one epoch.

    Training curves are redrawn every epoch from what is on disk right now, so a download
    running alongside adds data as it goes. `coverage` says how much of the selection that is.
    """
    on_disk = is_on_disk(candidates)
    pool = candidates[(candidates.split == "train") & on_disk]
    seed_of_epoch = seed + 1_000_003 * (epoch - 1)
    if selection.task == "none":
        wanted = len(pool) if selection.curves_per_epoch == 0 else min(selection.curves_per_epoch, len(pool))
        training = pool.sample(wanted, random_state=seed_of_epoch)
    else:
        positives = pool[pool.label == 1]
        negatives = draw_negatives_like_positives(positives, pool[pool.label == 0],
                                                  selection.negatives_per_positive, seed_of_epoch)
        training = pd.concat([positives, negatives]).sample(frac=1, random_state=seed_of_epoch)
    validation = curves_for_evaluation(candidates, selection, "validation", seed)
    coverage = {"curves_in_selection": len(candidates), "curves_on_disk": int(on_disk.sum())}
    return training.reset_index(drop=True), validation, coverage
