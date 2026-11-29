"""Tests for data/: downloading and storing curves, preprocessing, labels, curve selection.

    uv run python -m unittest discover tests

No network and no GPU. The three reference curves are real sector-1 curves, with results
saved from the first version of this project, so these tests also guard against the
science changing by accident.
"""
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pyarrow as pa
import requests
import torch
from astropy.io import fits

from astro_data_lab.data import catalogue_signal_labels as labels
from astro_data_lab.data import curve_selection_and_labelling as selection
from astro_data_lab.data import light_curve_download_and_storage as storage
from astro_data_lab.data import preprocessing_steps_and_batching as preprocessing
from astro_data_lab.recipe_settings_and_loading import CurveSelection, InputRepresentation, load_input_representation

REFERENCE_FOLDER = Path(__file__).parent / "reference_light_curves"
REFERENCE_FILES = {
    25155310: "known_planet_toi_114_tic_25155310_sector_01.npz",
    30037565: "borderline_candidate_toi_1209_tic_30037565_sector_01.npz",
    8196173: "uncatalogued_star_tic_8196173_sector_01.npz",
}
FIRST_VERSION = json.loads((REFERENCE_FOLDER / "measurements_from_the_first_version.json").read_text())


def reference_curve(tic_id: int) -> storage.Curve:
    saved = np.load(REFERENCE_FOLDER / REFERENCE_FILES[tic_id])
    zeros = np.zeros(len(saved["time"]), np.float32)
    return storage.Curve(tic_id=tic_id, sector=1, time=saved["time"], flux=saved["flux"], flux_err=zeros,
                         sap_flux=saved["flux"], background=zeros, centroid_col=zeros.astype(np.float64),
                         centroid_row=zeros.astype(np.float64), quality=saved["quality"])


def first_version_model_input(tic_id: int) -> np.ndarray:
    return np.load(REFERENCE_FOLDER / REFERENCE_FILES[tic_id])["transit_input"]


def small_tess_file(tic_id: int = 42, sector: int = 7, readings: int = 300) -> tuple[bytes, dict]:
    """A small file laid out like a TESS light curve: big-endian numbers, NaN gaps, a flagged reading."""
    random = np.random.default_rng(0)
    columns = {
        "TIME": 1000 + np.arange(readings) * 2 / 1440,
        "PDCSAP_FLUX": random.normal(1000, 1, readings).astype(">f4"),
        "PDCSAP_FLUX_ERR": np.ones(readings, ">f4"),
        "SAP_FLUX": random.normal(990, 1, readings).astype(">f4"),
        "SAP_BKG": random.normal(50, 1, readings).astype(">f4"),
        "MOM_CENTR1": random.normal(1035.123456789, 1e-3, readings),
        "MOM_CENTR2": random.normal(512.5, 1e-3, readings),
        "QUALITY": np.zeros(readings, ">i4"),
    }
    columns["PDCSAP_FLUX"][10:20] = np.nan
    columns["QUALITY"][30] = 128
    fits_formats = {"TIME": "D", "MOM_CENTR1": "D", "MOM_CENTR2": "D", "QUALITY": "J"}
    table = fits.BinTableHDU.from_columns(
        [fits.Column(name, fits_formats.get(name, "E"), array=values) for name, values in columns.items()],
        name="LIGHTCURVE")
    primary = fits.PrimaryHDU()
    primary.header["TICID"] = tic_id
    primary.header["SECTOR"] = sector
    content = io.BytesIO()
    fits.HDUList([primary, table]).writeto(content)
    return content.getvalue(), columns


class WithTemporaryDataFolder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.enterContext(mock.patch.dict(os.environ, {"ASTRO_DATA_DIR": folder.name}))


class DownloadAndStorage(WithTemporaryDataFolder):
    ONE_CURVE = pd.DataFrame({"filename": ["tess2019-s0007-0000000000000042-0144-s_lc.fits"],
                              "sector": [7], "tic_id": [42]})

    def download_with_responses(self, responses):
        session = mock.Mock()
        session.get.side_effect = responses
        with mock.patch.object(storage, "http_session", return_value=session), mock.patch.object(storage.time, "sleep"):
            return storage.download(self.ONE_CURVE, simultaneous_downloads=1, min_free_gib=0), session

    def test_a_stored_curve_equals_the_tess_file_exactly(self):
        content, columns = small_tess_file()
        summary, _ = self.download_with_responses([mock.Mock(content=content)])
        curve = storage.read_curve(7, 42)
        self.assertEqual(summary["downloaded"], 1)
        for name, tess_name in storage.TESS_COLUMNS.items():
            stored = getattr(curve, name)
            self.assertEqual(stored.dtype, columns[tess_name].dtype.newbyteorder("="), name)
            np.testing.assert_array_equal(stored, columns[tess_name], err_msg=name)
        self.assertTrue(np.isnan(curve.flux[10:20]).all())

    def test_a_curve_on_disk_is_not_downloaded_again(self):
        content, _ = small_tess_file()
        self.download_with_responses([mock.Mock(content=content)])
        summary, session = self.download_with_responses([])
        self.assertEqual(summary["downloaded"], 0)
        session.get.assert_not_called()

    def test_download_falls_back_to_mast_when_s3_fails(self):
        content, _ = small_tess_file()
        summary, session = self.download_with_responses([requests.ConnectionError("s3 down"), mock.Mock(content=content)])
        self.assertEqual(summary["downloaded"], 1)
        self.assertIn("amazonaws.com", session.get.call_args_list[0].args[0])
        self.assertIn("mast.stsci.edu", session.get.call_args_list[1].args[0])

    def test_a_file_for_the_wrong_star_is_rejected(self):
        wrong_star, _ = small_tess_file(tic_id=43)
        summary, _ = self.download_with_responses([mock.Mock(content=wrong_star)] * 6)
        self.assertEqual((summary["downloaded"], summary["failed"]), (0, 1))
        self.assertFalse(storage.is_on_disk(self.ONE_CURVE)[0])

    def test_the_index_is_built_from_mast_file_lists(self):
        filenames = ["tess2018206045859-s0001-0000000025155310-0120-s_lc.fits",
                     "tess2018206045859-s0001-0000000008196173-0120-s_lc.fits"]
        file_list = "#!/bin/sh\n" + "\n".join(f"curl -C - -L -o {name} https://mast.stsci.edu/x?uri={name}"
                                              for name in filenames)
        with mock.patch.object(storage.requests, "get", return_value=mock.Mock(text=file_list)):
            index = storage.build_index(1, 1)
        self.assertEqual(sorted(index.tic_id), [8196173, 25155310])
        self.assertEqual(storage.load_index().split.tolist(), [storage.split_of(tic_id) for tic_id in index.tic_id])

    def test_stars_are_split_80_10_10_and_always_the_same_way(self):
        splits = pd.Series([storage.split_of(tic_id) for tic_id in range(20000)]).value_counts(normalize=True)
        self.assertAlmostEqual(splits["train"], 0.8, delta=0.02)
        self.assertAlmostEqual(splits["validation"], 0.1, delta=0.01)
        self.assertEqual(storage.split_of(25155310), "test")


class Preprocessing(unittest.TestCase):
    def test_detrended_recipe_reproduces_the_first_version_exactly(self):
        preprocess = preprocessing.build_preprocessing(load_input_representation("flux_detrended_10min_bins"))
        for tic_id in REFERENCE_FILES:
            np.testing.assert_array_equal(preprocess(reference_curve(tic_id)), first_version_model_input(tic_id))

    def test_variability_recipe_keeps_gaps_as_nan_and_deep_transits_visible(self):
        recipe = load_input_representation("flux_with_stellar_variability_10min_bins")
        model_input = preprocessing.build_preprocessing(recipe)(reference_curve(25155310))
        self.assertEqual(model_input.shape, (preprocessing.model_input_length(recipe),))
        self.assertTrue(np.isnan(model_input[-50:]).all())    # the grid is longer than the sector
        self.assertLess(np.nanmin(model_input), -8)           # 7000 ppm transits, in units of scatter

    def test_running_median_removes_a_slow_trend_and_keeps_a_transit(self):
        time = np.arange(0, 10, 2 / 1440)
        flux = 0.01 * np.sin(2 * np.pi * time / 8)            # an 8-day wave
        flux[(time > 5) & (time < 5.1)] -= 0.005              # a 2.4-hour, 5000 ppm dip
        _, detrended = preprocessing.subtract_running_median(time, flux, clip_upward_sigma=None)
        self.assertLess(np.abs(detrended[time < 4]).max(), 2e-4)
        self.assertAlmostEqual(detrended[(time > 5.02) & (time < 5.08)].mean(), -0.005, delta=1e-3)

    def test_a_curve_with_negative_flux_is_rejected(self):
        curve = reference_curve(8196173)
        negative = storage.Curve(**{**curve.__dict__, "flux": -np.abs(curve.flux)})
        preprocess = preprocessing.build_preprocessing(load_input_representation("flux_detrended_10min_bins"))
        self.assertRaises(ValueError, preprocess, negative)

    def test_mistakes_in_a_recipe_are_reported_before_any_curve_is_read(self):
        readings = {"flux": "pdcsap"}
        for steps in (["relative_to_median", "smooth", "average_into_bins"],               # unknown step
                      ["relative_to_median"],                                              # no fixed length
                      ["relative_to_median", {"average_into_bins": {"minute": 10}}]):      # misspelt setting
            with self.assertRaises(ValueError, msg=steps):
                preprocessing.build_preprocessing(InputRepresentation(readings=readings, steps=steps))

    def test_batches_mark_gaps_and_count_skipped_curves(self):
        batch = preprocessing.collate([(torch.tensor([1.0, float("nan"), 3.0]), 1), None,
                                       (torch.tensor([4.0, 5.0, 6.0]), 0)])
        self.assertEqual(batch.values.tolist(), [[1.0, 0.0, 3.0], [4.0, 5.0, 6.0]])
        self.assertEqual(batch.observed.tolist(), [[True, False, True], [True, True, True]])
        self.assertEqual((batch.labels.tolist(), batch.skipped), ([1, 0], 1))
        nothing_usable = preprocessing.collate([None, None])
        self.assertEqual((len(nothing_usable.labels), nothing_usable.skipped), (0, 2))


class CatalogueSignalLabels(WithTemporaryDataFolder):
    def store_reference_curve(self, tic_id: int) -> None:
        curve = reference_curve(tic_id)
        table = pa.table({name: getattr(curve, name) for name in storage.TESS_COLUMNS})
        storage.write_curve_file(table, storage.curve_path(1, tic_id))

    def test_catalogued_transits_are_measured_as_in_the_first_version(self):
        for tic_id in (25155310, 30037565):
            self.store_reference_curve(tic_id)
            first_version = FIRST_VERSION[str(tic_id)]
            measured, = labels.measure_signals_in_curve((1, tic_id, [first_version["toi"]]))
            expected = first_version["check"]
            self.assertEqual(measured["status"], "checked")
            self.assertEqual(measured["transits_in_window"], expected["n_transits_in_window"])
            self.assertEqual(measured["transits_seen"], expected["n_transits_observed"])
            self.assertAlmostEqual(measured["predicted_snr"], expected["snr"], places=6)
            self.assertAlmostEqual(measured["measured_depth_ppm"], expected["measured_depth_ppm"], places=6)
            self.assertAlmostEqual(measured["measured_snr"], expected["measured_snr"], places=6)

    def test_a_curve_that_is_not_on_disk_is_reported_not_guessed(self):
        measured, = labels.measure_signals_in_curve((1, 999, [{}]))
        self.assertEqual(measured, {"status": "not_on_disk"})

    def test_transit_times_follow_the_period(self):
        np.testing.assert_allclose(labels.transit_times(10.0, 3.0, 0.0, 9.5), [1.0, 4.0, 7.0])
        self.assertEqual(len(labels.transit_times(10.0, float("nan"), 0.0, 9.5)), 0)   # a single transit, outside
        self.assertEqual(labels.transit_times(5.0, float("nan"), 0.0, 9.5).tolist(), [5.0])

    def test_a_transit_in_a_gap_is_not_counted_as_seen(self):
        time = np.arange(0, 10, 2 / 1440)
        time = time[(time < 3.9) | (time > 4.1)]              # a gap over the transit at day 4
        self.assertEqual(labels.count_transits_seen(np.array([1.0, 4.0, 7.0]), 2.0, time), 2)

    def test_catalogues_are_merged_into_one_table_of_signals(self):
        catalogues = {
            "toi": pd.DataFrame({"toi": [114.01], "tid": [25155310], "tfopwg_disp": ["KP"], "pl_tranmid": [2458327.52],
                                 "pl_orbper": [3.2888], "pl_trandurh": [3.44], "pl_trandep": [7005.7]}),
            "eclipsing_binaries": pd.DataFrame({"tess_id": [77], "signal_id": [1], "bjd0": [1544.16], "period": [2.0],
                                                "prim_width_pf": [0.05], "prim_depth_pf": [0.1]}),
            "confirmed_planets": pd.DataFrame({"pl_name": ["a b", "c b"], "hostname": ["a", "c"],
                                               "tic_id": ["TIC 25155310", "TIC 555"]}),
        }
        signals = labels.catalogued_signals(catalogues).set_index("signal")
        self.assertEqual(sorted(signals.index), ["EB-77.1", "HOST-555", "TOI-114.01"])   # the TOI star is not also a HOST
        self.assertAlmostEqual(signals.loc["TOI-114.01", "epoch_btjd"], 1327.52, places=6)
        self.assertAlmostEqual(signals.loc["EB-77.1", "duration_hours"], 2.4)
        self.assertAlmostEqual(signals.loc["EB-77.1", "depth_ppm"], 100000.0)


class CurveSelectionAndLabelling(unittest.TestCase):
    SIGNALS = pd.DataFrame({
        "sector": [1, 1, 2, 3, 4, 5, 6, 7],
        "tic_id": [10, 10, 20, 30, 40, 50, 60, 70],
        "disposition": ["KP", "PC", "PC", "PC", "EB", "FP", "CP", "KP"],
        "status": ["checked"] * 7 + ["not_on_disk"],
        "transits_seen": [3, 2, 0, 2, 5, 3, 1, np.nan],
        "period_days": [3.0, 9.0, 40.0, 5.0, 2.0, 4.0, 30.0, 3.0],
        "predicted_snr": [50.0, 20.0, 0.0, 4.0, 90.0, 20.0, 9.0, np.nan],
        "measured_snr": [40.0, 15.0, np.nan, 5.0, 80.0, 15.0, 2.0, np.nan],
    })
    TRANSIT_TASK = CurveSelection(sectors=[1, 9], task="transit")

    def test_each_signal_gets_the_first_reason_it_fails(self):
        verdicts = selection.why_each_signal_counts_or_not(self.SIGNALS, self.TRANSIT_TASK).tolist()
        self.assertEqual(verdicts, [
            "positive", "positive", "too few transits in this sector", "too shallow for this curve's noise",
            "eclipsing binary", "TOI disposition FP", "dip not measured at the catalogued times",
            "not checked: not_on_disk"])

    def test_a_recipe_can_limit_positives_to_orbits_it_can_catch(self):
        strict = CurveSelection(sectors=[1, 9], task="transit", min_transits_seen=3, max_period_days=2.5)
        verdicts = selection.why_each_signal_counts_or_not(self.SIGNALS, strict).tolist()
        self.assertEqual(verdicts[0], "period longer than the recipe allows")
        self.assertEqual(verdicts[1], "too few transits in this sector")

    def test_curves_get_a_label_a_signal_count_and_a_reason(self):
        index = pd.DataFrame({"filename": "f", "tic_id": [10, 20, 40, 99], "sector": [1, 2, 4, 1], "split": "train"})
        with mock.patch.object(selection, "load_index", return_value=index), \
                mock.patch.object(selection, "load_labels", return_value=self.SIGNALS.copy()):
            labelled = selection.label_curves(self.TRANSIT_TASK).set_index("tic_id")
        self.assertEqual(labelled.label.to_dict(), {10: 1, 20: -1, 40: -1, 99: 0})
        self.assertEqual(labelled.n_signals.to_dict(), {10: 2, 20: 0, 40: 0, 99: 0})    # two planets in one curve
        self.assertEqual(labelled.reason[99], "uncatalogued star")
        self.assertEqual(labelled.reason[40], "eclipsing binary")

    def test_a_fraction_is_a_fixed_subset_of_the_stars(self):
        tic_ids = np.repeat(np.arange(1000, 6000), 2)
        index = pd.DataFrame({"filename": "f", "tic_id": tic_ids, "sector": np.tile([1, 2], 5000), "split": "train"})
        with mock.patch.object(selection, "load_index", return_value=index):
            small = selection.select_curves(CurveSelection(sectors=[1, 2], fraction=0.05))
            large = selection.select_curves(CurveSelection(sectors=[1, 2], fraction=0.2))
            one_sector = selection.select_curves(CurveSelection(sectors=[2, 2]))
        self.assertAlmostEqual(small.tic_id.nunique() / 5000, 0.05, delta=0.015)
        self.assertTrue(set(small.tic_id) <= set(large.tic_id))
        self.assertTrue((small.groupby("tic_id").size() == 2).all())    # every sector of a chosen star
        self.assertEqual(len(one_sector), 5000)

    def test_negatives_come_from_the_same_sectors_as_the_positives(self):
        positives = pd.DataFrame({"sector": [1, 1, 2], "tic_id": [1, 2, 3], "label": 1})
        negatives = pd.DataFrame({"sector": [1] * 50 + [2] * 50 + [3] * 50, "tic_id": range(100, 250), "label": 0})
        drawn = selection.draw_negatives_like_positives(positives, negatives, per_positive=3, seed=0)
        self.assertEqual(drawn.sector.value_counts().to_dict(), {1: 6, 2: 3})          # none from sector 3

    def test_training_uses_only_curves_on_disk_and_never_validation_stars(self):
        candidates = pd.DataFrame({"sector": 1, "tic_id": range(100), "split": ["train"] * 80 + ["validation"] * 20})
        on_disk = np.array([True] * 40 + [False] * 40 + [True] * 20)
        unlabelled = CurveSelection(sectors=[1, 1], validation_curves=5)
        with mock.patch.object(selection, "is_on_disk", return_value=on_disk):
            training, validation, coverage = selection.curves_for_epoch(candidates, unlabelled, epoch=1, seed=0)
            next_epoch, same_validation, _ = selection.curves_for_epoch(candidates, unlabelled, epoch=2, seed=0)
        self.assertEqual(sorted(training.tic_id), list(range(40)))
        self.assertEqual(coverage, {"curves_in_selection": 100, "curves_on_disk": 60})
        self.assertTrue((validation.split == "validation").all())
        self.assertEqual(len(validation), 5)
        self.assertEqual(validation.tic_id.tolist(), same_validation.tic_id.tolist())   # validation never changes
        self.assertNotEqual(training.tic_id.tolist(), next_epoch.tic_id.tolist())       # training order does


if __name__ == "__main__":
    unittest.main()
