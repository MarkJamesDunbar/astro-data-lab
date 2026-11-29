# Astro Data Lab

Plain Python functions for training your own models on TESS light curves. The lab
handles the plumbing: what exists, downloading, caching and bounded disk use. You
write the parts that matter, in ordinary pandas and PyTorch: the labels, the
preprocessing, the model and the training loop.

Start with [`notebooks/getting_started.ipynb`](notebooks/getting_started.ipynb).
It runs every step on real data in about a minute.

To build a transit detector, follow [`notebooks/transit_detector.ipynb`](notebooks/transit_detector.ipynb):
it checks which curves really contain a transit, builds the labels, runs a BLS baseline,
and trains a transformer with the same functions the unattended runner uses:

```sh
python -m astro_data_lab.lab labels                                   # once: which curves show a transit -> labels/verified.csv
python -m astro_data_lab.experiment experiments/transformer_supervised.toml --output /data/astro-data-lab/runs/transformer-supervised
python -m astro_data_lab.experiment experiments/pretrain.toml               --output /data/astro-data-lab/runs/pretrain
python -m astro_data_lab.experiment experiments/transformer_finetune.toml   --output /data/astro-data-lab/runs/transformer-finetune
```

Each run logs to MLflow and writes `results.json`, `best.pt` and per-epoch validation scores.

## The steps

```python
from astro_data_lab.sync import sync
from astro_data_lab.tables import load_curves, load_tois, load_confirmed_planets
from astro_data_lab.lightcurves import read_lightcurve
from astro_data_lab.dataset import LightCurveDataset, pad_collate
from astro_data_lab.metrics import report, roc_auc, recall_at_fpr
from astro_data_lab.labels import transit_check, label_curves          # does this curve really show a transit?
from astro_data_lab.preprocessing import model_input, curve_summary     # detrend, bin, normalise
from astro_data_lab.baselines import bls_search                         # the classical baseline to beat
from astro_data_lab.experiment import select_tables, build_model, train_epoch, evaluate
```

Imports name the module that defines each function. For example,
`astro_data_lab.tables` is `src/astro_data_lab/tables.py`: it reads database
metadata, while `lightcurves.py` downloads and reads the actual light-curve arrays.

| step | function | input | output |
|---|---|---|---|
| 1. sync | `sync()` | — | catalogues and light-curve manifest updated in PostgreSQL |
| 2. tables | `load_curves()` | — | DataFrame, one row per light curve: `data_uri, tic_id, sector, size_bytes, split` |
| | `load_tois()` | — | DataFrame, one row per TESS Object of Interest: `toi, tic_id, disposition, epoch_btjd, period_days, duration_hours, depth_ppm` |
| | `load_confirmed_planets()` | — | DataFrame: `planet_name, tic_id, hostname, system_planet_count` |
| **you** | labels | the tables above | DataFrame with `data_uri`, `label` (int) and `split` |
| 3. read | `read_lightcurve(data_uri)` | a `data_uri` | `LightCurve`: `time, flux, flux_err, sap_flux, quality, tic_id, sector` as raw numpy arrays |
| **you** | `transform(lightcurve)` | a `LightCurve` | tensor or array, shape `(readings,)` or `(channels, readings)` |
| 4. batch | `LightCurveDataset(table, transform)` | labelled table, your transform | PyTorch Dataset: `(transform(lightcurve), label)` |
| | `pad_collate` | list of examples | batch `(x, mask, y)`: `x (batch, channels, longest)`, `mask` True where real |
| **you** | model, training loop | batches | a trained `nn.Module` |
| 5. score | `report(y_true, y_pred, class_names)` | labels and predictions | balanced accuracy, 95% interval, confusion matrix (print it) |

A full training setup is a normal PyTorch DataLoader:

```python
loader = DataLoader(LightCurveDataset(table, transform), batch_size=32, shuffle=True,
                    num_workers=8, collate_fn=pad_collate)
for x, mask, y in loader:
    ...
```

## What each piece does, and doesn't

- **The data.** TESS SPOC light curves at 2-minute cadence: one star observed for one
  ~27-day sector, about 18,000 readings. `sync` has indexed sectors 1–28: 547,402 curves of
  251,324 stars.
- **`split`** is fixed per star from a hash of its TIC ID: 80% train, 10% validation and
  10% test. Every sector of a star gets the same split, so models are always tested on
  stars they never trained on.
- **`read_lightcurve`** returns exactly what is in the file. NaNs and readings with quality
  flags set are kept; clean them in your `transform`.
- **`epoch_btjd`** in `load_tois()` is on the same time scale as `LightCurve.time`
  (BTJD = BJD − 2457000), so you can work out whether a transit falls inside a curve.
- **Caching.** The first read downloads the file, from MAST's public S3 copy with the MAST
  API as fallback; later reads take about 1 ms. Each cached curve takes about 0.4 MB. When the cache passes
  `LIGHTCURVE_CACHE_GIB`, the least recently used curves are deleted automatically. A
  deleted curve is downloaded again if needed, so there is nothing to clean up.
- **Big runs.** Downloads happen inside DataLoader workers, so `num_workers=8–16` downloads
  in parallel while the GPU trains. One pass over any number of curves works with any
  cache size. Repeat passes over more curves than fit in the cache download them again,
  so size the cache to your working set.
- **Bad data.** A curve that cannot be downloaded or read raises `LightCurveUnavailable`;
  a curve your `transform` rejects with `ValueError` (e.g. negative flux from a failed
  background subtraction, ~1 in 5,000) is treated the same way. `LightCurveDataset` skips
  both (counting them in `dataset.skipped`) and `pad_collate` drops them, so training
  never stops for one bad file. Any other exception in your `transform` is *not* hidden.
- **Labels.** A TOI describes a *star*; a training example is one *sector*. On real data
  only ~40% of planet-TOI curves contain a transit the SPOC pipeline itself could detect in
  that sector (long period, transit in the downlink gap, or too shallow for 27 days).
  `labels.transit_check` propagates the ephemeris into the sector and measures the dip,
  and `label_curves` labels a curve positive only if the transit is really there (SNR >= 7.1,
  measured dip >= 3 sigma). Known eclipsing binaries are kept out of the negative class.
  Uncatalogued stars are still only *weak* negatives.
- **Scoring.** Balanced accuracy is the mean of per-class recall. Always guessing one
  class scores 1 / number of classes, whatever the class mix. Compare models on it, and
  trust a difference only when the 95% intervals don't heavily overlap.

## Setup

1. Python 3.13 and [uv](https://docs.astral.sh/uv/); then `uv sync`.
2. `cp .env.example .env` and fill it in: PostgreSQL connection, a password file, and
   data folders.
3. From the repository root, `uv run --env-file .env python -m astro_data_lab.lab sync --max-sectors 30` creates the tables and indexes
   sectors (metadata only). Rerun it now and then; finished sectors are skipped.
4. Optional: an MLflow server (`MLFLOW_TRACKING_URI`) to log your runs.

The run script is `src/astro_data_lab/lab.py`, called as a Python module rather than
an installed command. For cache size, run
`uv run --env-file .env python -m astro_data_lab.lab cache`.

### Weekly updates

The installed user systemd timers run catalogue sync on Sundays at 03:00 and
manifest sync on Mondays at 03:00 (system local time):

```sh
uv run --env-file .env python -m astro_data_lab.lab sync --only catalogues
uv run --env-file .env python -m astro_data_lab.lab sync --only manifest --max-sectors 2 --refresh-one
```

Catalogue sync refreshes TOIs, confirmed planets and the TESS eclipsing-binary catalogue. Manifest sync indexes up to
two new sectors and refreshes the oldest previously indexed sector to pick up
new or changed products. These jobs download metadata, not light-curve payloads.
The installed units live in `~/.config/systemd/user/`; they are not installed by
`uv sync`. Check schedules with `systemctl --user list-timers 'astro-*'` and logs
with `journalctl --user -u astro-catalogues.service -u astro-mast.service`.

Check the installed jobs without starting them:

```sh
uv run python -m astro_data_lab.lab status
```

This prints whether each timer is enabled and active, the next scheduled run,
and the last service completion/result. Idle services are normal between runs.
It exits with status 1 for disabled/missing schedules, failed runs, missing run
history, or a systemd query error; 0 means the timers are ready and each service
is running or last completed successfully. It does not check database contents
or guarantee that upstream data is current. No database settings are needed.

### Cache size and speed

The shared cache lives under `ASTRO_DATA_DIR/lightcurves` and is capped at
`LIGHTCURVE_CACHE_GIB` (400 on this machine's 880 GiB volume; the 330 GiB free-space
floor still applies). A first pass over new curves is download-bound at ~10 curves/s;
cached passes run at ~1000 curves/s, so the cache is what makes repeated epochs cheap.
Increasing it does not speed up a cold first pass.

## Layout

```
src/astro_data_lab/
├── sync/            step 1: catalogues.py (NASA TOIs, confirmed planets, TESS eclipsing binaries), manifest.py
├── tables.py        step 2: load_curves, load_tois, load_confirmed_planets, load_eclipsing_binaries, split_of
├── lightcurves.py   step 3: read_lightcurve, LightCurve, the download cache
├── labels.py        transit_check (is the catalogued transit really in this sector?), label_curves
├── preprocessing.py clean, detrend, bin_to_grid, model_input, curve_summary
├── dataset.py       step 4: LightCurveDataset, pad_collate (NaN -> mask), map_curves
├── baselines.py     bls_search
├── metrics.py       report, roc_auc, average_precision, recall_at_fpr
├── models/          simple_cnn.py, transformer.py (encoder, classifier head, masked reconstruction)
├── experiment.py    select_tables, build_model, train_epoch, evaluate, run_experiment
├── lab.py           sync, labels, cache, status
├── database.py      PostgreSQL connection; applies schema.sql automatically
└── schema.sql       catalogue, eclipsing-binary and manifest tables
experiments/*.toml               settings for the runs above
notebooks/getting_started.ipynb  the data plumbing, one step at a time
notebooks/transit_detector.ipynb data analysis -> labels -> baseline -> model
```

The earlier framework (models, round-based trainer, foundation model, working paper)
is preserved in git history at commit `f864848`.

## Developing the lab

To change the lab itself (add a catalogue, a transform, a model, an experiment setting,
a `lab` subcommand, ...), see [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md): the
mental model, conventions, one how-to recipe per module, and how to check a change.
