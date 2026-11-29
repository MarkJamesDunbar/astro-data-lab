# Developing Astro Data Lab

A how-to for changing the lab itself: where each part lives, what it depends on, how to
change it safely and how to check the change. For *using* the lab (building labels,
training a model) read the [README](../README.md) and the notebooks; for astronomy terms
see the [glossary](GLOSSARY.md).

Contents

1. [The ten-minute mental model](#1-the-ten-minute-mental-model)
2. [Set up a development machine](#2-set-up-a-development-machine)
3. [Everyday commands](#3-everyday-commands)
4. [Conventions](#4-conventions)
5. [How-to recipes, one per part of the lab](#5-how-to-recipes)
   - [Database schema](#database-schema-schemasql-databasepy)
   - [Catalogue sync](#catalogue-sync-synccataloguespy)
   - [Manifest sync](#manifest-sync-syncmanifestpy)
   - [Table loaders](#table-loaders-tablespy)
   - [Light-curve download and cache](#light-curve-download-and-cache-lightcurvespy)
   - [Preprocessing / transforms](#preprocessing--transforms-preprocessingpy)
   - [Labels](#labels-labelspy)
   - [Datasets and batching](#datasets-and-batching-datasetpy)
   - [Baselines](#baselines-baselinespy)
   - [Metrics](#metrics-metricspy)
   - [Models](#models-models)
   - [Experiments and the training loop](#experiments-and-the-training-loop-experimentpy-experimentstoml)
   - [The `lab` command](#the-lab-command-labpy)
   - [Notebooks](#notebooks-notebooks)
   - [Scheduled jobs](#scheduled-jobs-systemd)
6. [Checking a change](#6-checking-a-change)
7. [Troubleshooting](#7-troubleshooting)
8. [Known gaps](#8-known-gaps)

---

## 1. The ten-minute mental model

The package is a straight pipeline of plain functions. Data flows left to right; each
module owns one stage and imports only from stages to its left.

```
 NASA / MAST (network)                         PostgreSQL                      disk cache             PyTorch
 ─────────────────────                         ──────────                      ──────────             ───────
 sync/catalogues.py ──► confirmed_planets, tess_objects_of_interest,
                        tess_eclipsing_binaries, catalogue_*            ──┐
 sync/manifest.py   ──► mast_products, ingestion_sync_runs              ──┤
                                                                          ▼
                                                                  tables.py  (DataFrames)
                                                                          │
                                   labels.py  ◄── preprocessing.py ◄── lightcurves.py (read_lightcurve, LRU cache)
                                       │                 │
                                       ▼                 ▼
                              labels/verified.csv    transform(curve) ──► dataset.py (LightCurveDataset, pad_collate)
                                       │                                          │
                                       └──────────────► experiment.py ◄───────────┘ ◄── models/ ◄── metrics.py
                                                              │
                                                 runs/<name>/{results.json, best.pt, last.pt, epoch-N-scores.csv} + MLflow
```

Three rules make the whole thing predictable:

- **The database is the only shared state, and `schema.sql` is the whole database.**
  Every statement is idempotent; `database.ensure_schema()` applies the file on every
  connection, so there are no migrations. Light curves are *never* stored in PostgreSQL,
  only metadata about them.
- **`read_lightcurve` returns the file untouched.** Everything that cleans, detrends,
  bins or normalises is a `transform`, so any experiment can choose a different one.
- **Everything the unattended runner does is a public function the notebook also calls.**
  `select_tables → build_model → train_epoch → evaluate` is the API; `run_experiment`
  just chains them.

Dependency direction (never import the other way; `lab.py` and `write_labels` import
lazily inside the function that needs the module):

```
database ← sync/*, tables
tables   ← labels (lazily, in write_labels)
lightcurves ← preprocessing ← labels, baselines
lightcurves ← dataset
dataset, lightcurves, metrics, models, preprocessing ← experiment
sync, labels, lightcurves ← lab
```

`experiment.py` does not import `labels.py`: the two meet only through
`ASTRO_DATA_DIR/labels/verified.csv`, which `write_labels` writes and `run_experiment`
reads. That file is the contract between "what is a positive" and "how do we train".

## 2. Set up a development machine

Requirements: Linux, Python 3.13, [uv](https://docs.astral.sh/uv/), a reachable
PostgreSQL server, and a disk for the light-curve cache. A GPU is optional (everything
falls back to CPU; the smoke configs are designed for it).

```sh
git clone git@github.com:MarkJamesDunbar/astro-data-lab.git
cd astro-data-lab
uv sync                               # creates .venv with the locked dependencies, including the dev group
cp .env.example .env                  # then edit .env
```

Fill in `.env`:

| variable | what it is | tip |
|---|---|---|
| `PGHOST PGPORT PGDATABASE PGUSER` | PostgreSQL connection | the role needs `CREATE` on the database; `ensure_schema` creates the tables |
| `ASTRO_DB_PASSWORD_FILE` | path to a file holding only the password | `chmod 600` it; the password never goes in `.env` or git |
| `ASTRO_DATA_DIR` | root for cache, labels and runs | curves go in `ASTRO_DATA_DIR/lightcurves`, labels in `ASTRO_DATA_DIR/labels/verified.csv` |
| `MAST_INVENTORY_DIR` | staging and lock file for manifest sync | any writable directory |
| `CATALOGUE_SNAPSHOT_DIR` | timestamped CSV copies of every catalogue download | grows ~a few MB per sync |
| `LIGHTCURVE_CACHE_GIB` | approximate LRU cap on the cache | on a laptop 20–50 is plenty for development |
| `FREE_SPACE_FLOOR_GIB` | refuse to download below this much free disk | set below your disk's free space or every download fails |
| `MLFLOW_TRACKING_URI` | optional tracking server | defaults to `http://127.0.0.1:5000`; `run_experiment` **requires** a reachable server |

The `.env` is not loaded automatically by Python. Three ways to supply it:

```sh
uv run --env-file .env python -m astro_data_lab.lab cache      # one command
set -a; source .env; set +a                                      # the whole shell session
# notebooks: the first cell calls dotenv.load_dotenv(root / ".env")
```

Create the schema and index a couple of sectors (metadata only, no light-curve payloads):

```sh
uv run --env-file .env python -m astro_data_lab.lab sync --max-sectors 2
```

For a fast development loop you do **not** need all 28+ sectors. Two sectors give
~30,000 curves and a few hundred positives, enough for the smoke experiments.

If you want MLflow locally:

```sh
uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///$HOME/mlflow.db
```

VS Code: select the interpreter `.venv/bin/python`; the notebooks use the same kernel
(`ipykernel` is in the dev group).

## 3. Everyday commands

All commands run from the repository root.

```sh
# environment
uv sync                                                        # after editing pyproject.toml
uv add <package>  /  uv add --group dev <package>              # add a runtime / dev dependency (updates uv.lock)
uv lock --upgrade-package <package>                            # bump one dependency

# housekeeping (python -m astro_data_lab.lab --help)
uv run --env-file .env python -m astro_data_lab.lab sync [--only catalogues|manifest] [--max-sectors N] [--refresh-one]
uv run --env-file .env python -m astro_data_lab.lab labels [--workers N]
uv run --env-file .env python -m astro_data_lab.lab cache
uv run python -m astro_data_lab.lab status                     # systemd timers; needs no database

# training
uv run --env-file .env python -m astro_data_lab.experiment experiments/smoke_classify.toml --output /tmp/runs/smoke-classify
uv run --env-file .env python -m astro_data_lab.experiment experiments/smoke_reconstruct.toml --output /tmp/runs/smoke-reconstruct

# tests (CPU only, no database or network)
uv run python -m unittest discover tests

# lint (ruff is not a project dependency; run it through uvx)
uvx ruff check src                                             # add --fix for the safe auto-fixes
uvx ruff format --diff src                                     # preview formatting, no files touched

# notebooks headless
uv run --env-file .env jupyter nbconvert --to notebook --execute notebooks/getting_started.ipynb --output /tmp/gs.ipynb

# quick REPL with everything loaded
uv run --env-file .env python -c "from astro_data_lab import *; print(load_curves().head())"
```

`--output` must not already exist; `run_experiment` refuses to overwrite a run.

## 4. Conventions

These are what the existing code does; follow them so the next person can read your
change the same way.

- **Plain functions over classes.** Only `LightCurve`, `Experiment`, `Report`,
  `ImportSummary` (frozen dataclasses), the two `Dataset`s and the `nn.Module`s are
  classes. State lives in DataFrames, dicts and files.
- **Module docstrings are the API reference.** Each module opens with a docstring that
  lists its public functions with signatures and one-line meanings (see
  [`tables.py`](../src/astro_data_lab/tables.py), [`preprocessing.py`](../src/astro_data_lab/preprocessing.py)).
  When you add a public function, add a line there, and keep the README's *Layout* and
  *The steps* sections in sync.
- **Import from the defining module**, e.g. `from astro_data_lab.tables import load_curves`.
  The package `__init__` re-exports only the five-step basics; `models/__init__.py` is
  deliberately empty.
- **No hidden behaviour.** Downloads, eviction, retries and skips print or warn; failures
  that should not stop training raise `LightCurveUnavailable` or `ValueError` and are
  skipped *only* for those two types. Anything else propagates.
- **Deterministic by construction.** Splits come from `split_of` (MD5 of the TIC ID);
  sampling takes `random_state` derived from `config.seed`; bootstrap intervals take
  `seed`. Never use unseeded randomness in data selection.
- **Idempotent writes.** Schema statements are `IF NOT EXISTS`; catalogue and manifest
  imports are `ON CONFLICT ... DO UPDATE`; files are written to `.part`/`.tmp` and
  `replace()`d atomically. Follow the same pattern for any new file or table.
- **Units in names.** `period_days`, `duration_hours`, `depth_ppm`, `epoch_btjd`,
  `size_bytes`, `*_gib`. Times in the database are BJD; times in DataFrames and
  `LightCurve.time` are BTJD (BJD − 2 457 000). Convert in SQL in `tables.py`, nowhere else.
- **Secrets.** Only the password *file path* is configured. Never log, print or commit a
  connection string with a password; `.env` is git-ignored.
- **Style.** `from __future__ import annotations`, type hints on public signatures,
  f-strings, long lines are tolerated (~120). British spelling in prose
  (`normalise`, `catalogue`), American in library names.
- **Comments** explain *why* (a threshold, a scaling law, a bias), not what; the
  docstrings in `preprocessing.py` and `labels.py` are the model.
- **Commit messages** use a `type: summary` prefix: `feat:`, `refactor:`, `docs:`,
  `chore:`, `archive:`.

## 5. How-to recipes

Each recipe: what the part does → files to touch → steps → how to check.

### Database schema (`schema.sql`, `database.py`)

*What.* [`schema.sql`](../src/astro_data_lab/schema.sql) is the complete database;
[`database.py`](../src/astro_data_lab/database.py) connects with the `PG*` variables and
applies the file under an advisory lock.

**Add a table or column**

1. Append `CREATE TABLE IF NOT EXISTS ...` / `CREATE INDEX IF NOT EXISTS ...` to
   `schema.sql`. For a new column on an existing table use
   `ALTER TABLE t ADD COLUMN IF NOT EXISTS c ...;` (idempotent, so it is safe to re-run).
2. Give every row-tracking table `first_seen_at` and `last_seen_at` as the others do.
3. Reference stars through `tic_objects(tic_id)`; insert into `tic_objects` with
   `ON CONFLICT DO NOTHING` before inserting rows that reference it (see
   `sync/catalogues.py::import_records`).
4. Comment the meaning and units of non-obvious columns in the SQL itself.

**Check**

```sh
uv run --env-file .env python -c "from astro_data_lab.database import ensure_schema; ensure_schema(); print('ok')"
psql "$PGDATABASE" -c '\d+ your_table'
```

Run `ensure_schema()` twice: the second run must be a no-op. Never write a statement
that is not idempotent (no bare `CREATE`, `INSERT` without `ON CONFLICT`, `DROP`).
Destructive changes (renames, type changes) are done by hand with `psql` once, then the
schema file is updated to describe the end state.

### Catalogue sync (`sync/catalogues.py`)

*What.* Downloads whole catalogues (NASA Exoplanet Archive TAP queries, or a CSV URL),
snapshots the raw bytes to `CATALOGUE_SNAPSHOT_DIR`, upserts them, and records every
added/changed record in `catalogue_change_events`.

**Add a catalogue** (e.g. a new variable-star list)

1. `schema.sql`: add the table (see above).
2. `catalogues.py`
   - add an entry to `CATALOGUES` with either `"query"` (TAP) or `"url"` (CSV), and the
     set of `columns` the response must contain;
   - add a branch to `prepare_records()` mapping each row to `{stable_key: {fields}}`,
     using `normalise_tic`, `optional_text`, `optional_float`; raise on missing keys and
     duplicates as the others do;
   - add a branch to `existing_records()` returning the same shape from the database;
   - add an `INSERT ... ON CONFLICT (key) DO UPDATE SET ..., last_seen_at = NOW()` branch
     to `import_records()`.
   `synchronise_catalogues()` iterates `CATALOGUES`, so the new entry is picked up
   automatically; a failure in any catalogue is recorded and stops the run.
3. `tables.py`: add a `load_<name>()` function (next recipe).
4. README: mention it in *Weekly updates* and *Layout*.

**Change which fields we keep from an existing catalogue:** update the TAP `query`, the
`columns` set, `prepare_records`, `existing_records`, the `INSERT`, the table in
`schema.sql`, and the `SELECT` in `tables.py`. The change-tracking compares the dicts
from `prepare_records` and `existing_records` for equality, so both must produce the same
keys and types or every row will be logged as "updated" on the next sync.

**Check**

```sh
uv run --env-file .env python -m astro_data_lab.lab sync --only catalogues
psql "$PGDATABASE" -c "SELECT catalogue, status, records_seen, records_added, records_changed FROM catalogue_sync_runs ORDER BY id DESC LIMIT 5"
```

A sync against an unchanged source must report `records_changed = 0`.

### Manifest sync (`sync/manifest.py`)

*What.* Asks MAST (via `astroquery`) which SPOC 2-minute light-curve files exist for a
sector, stages the list to `MAST_INVENTORY_DIR/.staging`, and upserts `mast_products`
inside one transaction together with an `ingestion_sync_runs` audit row. A sector is
"completed" once a run for `scope = 'sector:N'` has `status = 'completed'`; completed
sectors are skipped on later runs. An `flock` on `MAST_INVENTORY_DIR/.inventory.lock`
stops two syncs running together.

**Change the product filter** (e.g. also index fast-cadence `_fast-lc.fits`, or QLP):
edit the boolean filter in `discover_sector()`; if the filename pattern changes, update
`TIC_PATTERN` (and `_S3_NAME` in `lightcurves.py`, otherwise downloads fall back to the
slow MAST API). Note `mast_products.data_uri` is the primary key, so new product types
coexist with old rows; add a column if you need to tell them apart.

**Change scheduling behaviour** (how many sectors, refresh policy): `sync_incremental()`
is the loop; `oldest_completed_sector()` chooses the refresh target. The CLI flags in
`lab.py` map straight onto its arguments.

**Re-index one sector by hand**

```sh
uv run --env-file .env python -c "
from pathlib import Path; import os
from astro_data_lab.sync.manifest import inventory_lock, sync_sector
d = Path(os.environ['MAST_INVENTORY_DIR'])
with inventory_lock(d): sync_sector(5, d, 1, 1)"
```

**Check**

```sh
psql "$PGDATABASE" -c "SELECT scope, status, products_found, new_products, changed_products, not_seen_products FROM ingestion_sync_runs ORDER BY id DESC LIMIT 5"
psql "$PGDATABASE" -c "SELECT sector, COUNT(*) FROM mast_products GROUP BY sector ORDER BY sector"
```

A sector takes 10–30 minutes against MAST, so develop against the smallest sector you
can and keep `--max-sectors 1`.

### Table loaders (`tables.py`)

*What.* One function per table, returning a tidy DataFrame with documented columns.
This is the only place SQL is written for reading, and the only place units are
converted (BJD → BTJD, `0 → NaN` periods).

**Add a loader**

```python
def load_variable_stars() -> pd.DataFrame:
    """One row per catalogued variable star.

    Columns: tic_id, variability_type, period_days.
    """
    return _query("SELECT tic_id, variability_type, period_days FROM variable_stars "
                  "WHERE tic_id IS NOT NULL ORDER BY tic_id")
```

Rules: filter `tic_id IS NOT NULL`, `ORDER BY` the primary key for reproducibility,
document every column with type and meaning in the docstring, and add the function to the
module docstring list (and to `__init__.py` only if it is a core step).

**Change the split** (80/10/10 by star): `SPLITS` and `split_of()`. Changing either
silently moves stars between train/validation/test and invalidates every previous run
and `labels/verified.csv`; if you must, bump a comment with the date and regenerate labels.

**Check**

```sh
uv run --env-file .env python -c "from astro_data_lab.tables import load_variable_stars as f; t=f(); print(t.dtypes); print(t.head())"
```

### Light-curve download and cache (`lightcurves.py`)

*What.* `read_lightcurve(data_uri)` → `LightCurve` of raw arrays. On a miss it downloads
the FITS file (S3 mirror first, MAST API as fallback, 3 attempts each), keeps only the
columns in `_read_fits`, and saves `ASTRO_DATA_DIR/lightcurves/<sha256[:24]>.npz`
atomically. Every 50 saves per process it runs an LRU eviction (by `mtime`, which
`read_lightcurve` touches on each hit) down to 90% of `LIGHTCURVE_CACHE_GIB`, under an
`flock`. Downloads refuse to start below `FREE_SPACE_FLOOR_GIB`.

**Keep another FITS column** (e.g. `CENTROID_COL`, `BACKGROUND`)

1. Add the array to the dict in `_read_fits()`.
2. Add the field to the `LightCurve` dataclass with its dtype comment.
3. Cached `.npz` files written before the change lack the key, so `LightCurve(**arrays)`
   will raise `TypeError`. Either give the new field a default (`= None`) and tolerate it
   in transforms, or wipe the cache (`rm ASTRO_DATA_DIR/lightcurves/*.npz`; it refills on
   demand). Say which in the commit message.

**Change the download source or retry policy:** `download_urls()` orders sources;
`_download()` holds the retry loop, the per-process `requests.Session`, and the
atomic `.part → .npz` write. Keep the invariant that a half-written file is never visible
under the final name.

**Tune eviction:** `_evict_locked()`. It is deliberately approximate; do not make it
exact at the cost of listing the directory on every save.

**Check**

```sh
uv run --env-file .env python -c "
from astro_data_lab.tables import load_curves
from astro_data_lab.lightcurves import read_lightcurve, cache_info, io_counters
uri = load_curves().data_uri.iloc[0]
lc = read_lightcurve(uri); print(lc.tic_id, lc.sector, len(lc), lc.flux.dtype)
lc = read_lightcurve(uri); print(io_counters(), cache_info())"
```

Expect one download, then one cache hit. Test the fallback by temporarily breaking
`S3_URL`; the MAST API must still succeed.

### Preprocessing / transforms (`preprocessing.py`)

*What.* Pure functions from `LightCurve` (or arrays) to arrays. A **transform** is any
callable `LightCurve → ndarray | Tensor` of shape `(readings,)` or `(channels, readings)`,
with `NaN` meaning "no data here" (it becomes `mask=False` in `pad_collate`). Raise
`ValueError` for a curve that should be *skipped*; any other exception stops training.

**Write a new transform**

```python
def two_channel(curve: LightCurve) -> np.ndarray:
    """(2, GRID_LENGTH): detrended PDCSAP and SAP flux on the same 10-minute grid."""
    time, flux = clean(curve)
    keep = (curve.quality == 0) & np.isfinite(curve.sap_flux) & np.isfinite(curve.time)
    sap = curve.sap_flux[keep].astype(np.float64)
    sap = sap / np.median(sap) - 1
    start = float(time[0])
    pdc = bin_to_grid(time, detrend(time, flux), start)
    sap = bin_to_grid(curve.time[keep], detrend(curve.time[keep], sap), start)
    sigma = robust_std(pdc)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"Flat or empty curve: {curve.data_uri}")
    return np.stack([pdc, sap]).astype(np.float32) / sigma
```

Then register it so experiments can select it by name:
`experiment.py::TRANSFORMS = {..., "two_channel": two_channel}`. If the output is not
`(1, 4096)`-compatible, extend the validation in `Experiment.__post_init__` (the
transformer currently insists on `model_input`) and the model's input channels.

Constants that define the grid (`BIN_MINUTES`, `GRID_LENGTH`, `DETREND_WINDOW_DAYS`) are
shared with `baselines.py` and `labels.py`; changing them changes the baseline and the
label noise estimates too, which is intended (the comparison stays fair).

**Check** on real curves, including a known positive:

```sh
uv run --env-file .env python -c "
import pandas as pd, numpy as np
from astro_data_lab.experiment import labels_path
from astro_data_lab.lightcurves import read_lightcurve
from astro_data_lab.preprocessing import two_channel
t = pd.read_csv(labels_path()); uri = t[t.label == 1].data_uri.iloc[0]
x = two_channel(read_lightcurve(uri)); print(x.shape, x.dtype, np.isnan(x).mean(), np.nanmin(x), np.nanmax(x))"
```

Then run `experiments/smoke_classify.toml` with `transform = "two_channel"` and
`model = "simple_cnn"` (or your model). `map_curves(table, fn)` is the tool for checking
a transform over thousands of curves in parallel and finding the ones it rejects.

### Labels (`labels.py`)

*What.* Turns catalogue statements about *stars* into labels for *sectors*.
`transit_check(curve, tois)` propagates each TOI's ephemeris into the sector, counts
observed transits, predicts the SNR from the curve's own noise and measures the actual
dip; `label_curves()` combines that with the catalogues into `label ∈ {1, 0, −1}`;
`write_labels()` runs it over every PC/CP/KP curve and writes `labels/verified.csv`.

**Change a threshold** (`min_snr`, `min_transits`, `min_measured_snr`): they are
keyword arguments of `label_curves` with defaults at the top of the file
(`SPOC_DETECTION_SNR = 7.1`). Change the default, document why in the docstring, rerun
`lab labels`. The `checks` DataFrame is cached on disk only as light curves, so a rerun
costs minutes, not the original download.

**Add a new negative-exclusion catalogue** (keep some class of star out of label 0):
load it in `write_labels()` and union its `tic_id`s into `catalogued` inside
`label_curves()` the way `eclipsing_binaries` is.

**Add a new label class** (e.g. `2 = eclipsing binary`): assign it in `label_curves()`,
then update `select_tables()` in `experiment.py` (it assumes binary 1-vs-0 for
`classify`), `ClassifierHead(num_classes=...)`, `loss_for()`, and `evaluate()` (the
ranking metrics are binary; `report()` is already multi-class).

**Check**

```sh
uv run --env-file .env python -m astro_data_lab.lab labels --workers 8
uv run --env-file .env python -c "
import pandas as pd; from astro_data_lab.experiment import labels_path
t = pd.read_csv(labels_path()); print(t.label.value_counts()); print(t.groupby('split').label.value_counts().unstack())"
```

Sanity: positives should be roughly 40% of planet-TOI curves; no star may appear in two
splits; label −1 must be excluded by `select_tables` (it is).

### Datasets and batching (`dataset.py`)

*What.* `LightCurveDataset` → `(transform(curve), label)` or `None` for a skipped curve;
`pad_collate` → `(x, mask, y)` with right zero-padding and `mask` False in gaps and
padding; `map_curves` → DataFrame of `fn(curve)` over a table, with an `error` column for
rejects.

**Return extra per-item data** (e.g. `tic_id` for analysis): extend `__getitem__` to
return a 3-tuple and `pad_collate` to pass it through; update `train_epoch`/`evaluate`
unpacking and the README's `for x, mask, y in loader` examples. Prefer joining on
`data_uri` afterwards (as `run_experiment` does for `epoch-N-scores.csv`) if you only
need it offline.

**Skip a new failure mode:** raise `ValueError` from the transform; do not widen the
`except` in `__getitem__`.

**Check** with a tiny table and `num_workers=0` first (exceptions surface in-process),
then `num_workers=8`:

```sh
uv run --env-file .env python -c "
import pandas as pd, torch
from torch.utils.data import DataLoader
from astro_data_lab.dataset import LightCurveDataset, pad_collate
from astro_data_lab.preprocessing import model_input
from astro_data_lab.experiment import labels_path
t = pd.read_csv(labels_path()).query('label >= 0').head(8)
x, m, y = next(iter(DataLoader(LightCurveDataset(t, model_input), batch_size=8, collate_fn=pad_collate)))
print(x.shape, m.shape, y, m.float().mean().item())"
```

### Baselines (`baselines.py`)

*What.* `bls_search(curve)` runs Box Least Squares on exactly the data the model sees
(`clean → detrend → bin_to_grid`) and returns detection statistics.

**Add a baseline:** write `my_search(curve) -> dict` returning at least `data_uri`,
`tic_id`, `sector` and a score column, built on the same preprocessing steps so the
comparison is fair. Run it with `map_curves(table, my_search)` and score with
`metrics.roc_auc(labels, scores)` / `recall_at_fpr`. Add it to the notebook's baseline
section so the number is kept.

### Metrics (`metrics.py`)

*What.* `report()` (balanced accuracy with bootstrap CI, confusion matrix) for
hard predictions; `roc_auc`, `average_precision`, `recall_at_fpr` for scores. Pure
numpy, no sklearn.

**Add a metric:** take `(y_true, score)` or `(y_true, y_pred)` sequences, validate with
`_binary()` where applicable, return a `float`, document what chance level looks like.
Then surface it in `experiment.evaluate()` so it is logged to MLflow and `results.json`.

**Check** against a hand-computed case:

```sh
uv run python -c "
from astro_data_lab.metrics import roc_auc, recall_at_fpr, report
print(roc_auc([0,0,1,1],[0.1,0.4,0.35,0.8]))   # 0.75
print(report([0,0,1,1],[0,1,1,1], ['no','yes']))"
```

### Models (`models/`)

*What.* Any `nn.Module` with `forward(x, mask) -> logits`, where
`x: (batch, channels, length)` float and `mask: (batch, length)` bool. The training loop
does not care which model it gets. [`simple_cnn.py`](../src/astro_data_lab/models/simple_cnn.py)
is the 17-line minimum; [`transformer.py`](../src/astro_data_lab/models/transformer.py)
adds a patch encoder plus `ClassifierHead` / `ReconstructionHead`.

**Add a model**

1. Create `models/my_model.py` with a module docstring stating input shape, parameter
   count at the default size, and the design choices.
2. Respect `mask`: pool or attend only where `mask` is True (see `SimpleCNN.forward`'s
   `masked_fill(-inf)` + `amax`, or `AttentionPool`). Never let padding leak into the
   prediction.
3. Register it: in `experiment.py` import it, add its name to the `model` validation in
   `Experiment.__post_init__`, and add a branch in `build_model()`. If it needs settings,
   add fields to `Experiment` with defaults (see next recipe).
4. If it should support pretraining, give it an encoder that returns `(tokens, present)`
   and implements `patchify`, so `ReconstructionHead` and `masked_reconstruction_loss`
   work unchanged; otherwise reject `objective = "reconstruct"` in `__post_init__`.
5. Add an `experiments/<model>_smoke.toml` with a tiny size.

**Check** a forward and backward pass on CPU with a padded batch before touching data:

```sh
uv run python -c "
import torch; from astro_data_lab.models.my_model import MyModel
m = MyModel(); x = torch.randn(4, 1, 4096); mask = torch.rand(4, 4096) > 0.3; mask[0, 2000:] = False
out = m(x, mask); print(out.shape, sum(p.numel() for p in m.parameters()))
out.sum().backward(); print('grad ok')"
```

Then `experiments/smoke_classify.toml` with `model = "my_model"`.

### Experiments and the training loop (`experiment.py`, `experiments/*.toml`)

*What.* `Experiment` is a frozen dataclass of every setting, filled from a TOML file;
`select_tables` picks curves per epoch; `build_model`, `make_optimizer` (AdamW, warmup +
cosine), `train_epoch` (AMP, grad clipping, JSON progress lines, MLflow), `evaluate`;
`run_experiment` chains them, writes `results.json`, `last.pt`, `best.pt` (by validation
AUC or reconstruction skill) and `epoch-N-scores.csv`.

**Add a setting**

1. Add a field with a default and a trailing comment to `Experiment`. Defaults must
   reproduce current behaviour so existing TOML files keep working.
2. Validate combinations in `__post_init__`.
3. Use it. Settings are logged with `mlflow.log_params(asdict(config))` and saved in
   checkpoints automatically.
4. Set it in a TOML file; unknown keys raise `TypeError` at load, which is the intended
   guard against typos.

**Add an experiment:** copy the nearest `experiments/*.toml`, change settings, add a
one-line comment at the top saying what question it answers. Register nothing; the file
path is the argument. Point `pretrained` at an existing `best.pt`.

**Change the loop** (new loss, schedule, augmentation): `loss_for` is the seam for the
objective; `make_optimizer` for the schedule; augmentation belongs in a transform (so it
runs in DataLoader workers) or, if it needs the batch, at the top of the step in
`train_epoch`. Keep the loop readable: the point of the file is that the whole training
procedure fits on one screen.

**Resume / inspect a checkpoint**

```sh
uv run python -c "
import torch; c = torch.load('/tmp/runs/smoke-classify/best.pt', map_location='cpu', weights_only=True)
print(c['epoch'], c['config']); print(list(c['model'])[:5])"
```

Checkpoints hold `{"model": state_dict, "config": asdict(Experiment), "epoch"}`;
`build_model(Experiment(**c["config"]))` rebuilds the module.

**Check:** the two smoke configs. They run in about a minute on CPU with a warm cache.
`skill` in the training log should climb above 0 and `auc` above 0.5; the numbers
themselves do not matter, the plumbing does. Then look at the run in MLflow.

### The `lab` command (`lab.py`)

*What.* `argparse` front-end for housekeeping: `sync`, `labels`, `cache`, `status`. It
imports the heavy modules lazily inside each branch so `--help` and `status` stay fast
and database-free.

**Add a subcommand**

1. `commands.add_parser("name", help="...")` plus its arguments.
2. An `elif args.command == "name":` branch that imports what it needs *inside* the
   branch and calls a function from the owning module; the CLI contains no logic.
3. Validate argument combinations with `parser.error(...)`.
4. Document the command in the README (*Setup* or *Weekly updates*) and the module
   docstring on line 1.

Training is intentionally a separate entry point (`python -m astro_data_lab.experiment`);
keep it that way.

### Notebooks (`notebooks/`)

*What.* [`getting_started.ipynb`](../notebooks/getting_started.ipynb) walks the plumbing;
[`transit_detector.ipynb`](../notebooks/transit_detector.ipynb) is the full research
path. Both load `.env` in their first cell and call only public functions.

- The notebook must never contain a second copy of library logic. If a cell grows a
  useful function, move it into the package and import it.
- Keep cell outputs committed for the walkthrough notebooks (that is how they document
  results), but clear outputs that contain absolute paths or large arrays. Generated
  `.gif`/`.mp4` are git-ignored.
- When you rename or change a public function, grep the notebooks:
  `grep -l 'old_name' notebooks/*.ipynb`.
- Headless validation after a library change:
  `uv run --env-file .env jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1800 notebooks/getting_started.ipynb --output /tmp/gs.ipynb`

### Scheduled jobs (systemd)

*What.* Two user timers (`~/.config/systemd/user/astro-catalogues.timer`,
`astro-mast.timer`) run `lab sync --only catalogues` on Sundays and
`lab sync --only manifest --max-sectors 2 --refresh-one` on Mondays via
`uv run --env-file .env` from the repository root. They are **not** installed by the
repository; `lab status` checks them.

Changing a job's arguments: edit the `ExecStart` in the `.service` file, then
`systemctl --user daemon-reload`. Run it once by hand to check:
`systemctl --user start astro-mast.service && journalctl --user -u astro-mast.service -f`.
If you add a timer, add its name to the tuple in `lab.py::check_status`.

## 6. Checking a change

The checklist, fastest first:

1. **Unit tests.** `tests/test_lab.py` (committed; CPU only, no database or network, the
   FITS download is mocked) runs with
   `uv run python -m unittest discover tests`. If `tests/` is missing from your working
   tree, restore it with `git checkout HEAD -- tests/`. Add a test there for any new
   pure function; follow the existing style (`unittest`, `mock.patch` on
   `lightcurves._session`, temporary `ASTRO_DATA_DIR`).
2. **Import and lint.**
   `uv run python -c "import astro_data_lab.experiment, astro_data_lab.sync.catalogues"` and
   `uvx ruff check src`. Do not introduce new ruff findings; fixing pre-existing ones is
   a separate `chore:` commit.
3. **The recipe's own check** above (the snippet that exercises just your part).
4. **Smoke run** if you touched anything from `preprocessing.py` rightwards:
   `experiments/smoke_classify.toml` (and `smoke_reconstruct.toml` for the transformer)
   to a fresh `--output`.
5. **Schema idempotence** if you touched `schema.sql`: `ensure_schema()` twice.
6. **Docs.** Module docstring list, README *Layout* / *The steps* table, this guide if
   the recipe changed, `.env.example` if you added a variable.
7. **Notebooks** still execute if you renamed anything public.

Scratch outputs go under `/tmp` or `ASTRO_DATA_DIR/runs/`, never into the repository.

## 7. Troubleshooting

| symptom | cause | fix |
|---|---|---|
| `KeyError: 'PGHOST'` / `'ASTRO_DB_PASSWORD_FILE'` | `.env` not loaded | prefix with `uv run --env-file .env`, or `load_dotenv` in a notebook |
| `psycopg.OperationalError: ... password authentication failed` | wrong password file or trailing newline issue | the file is `.strip()`ped, so check the path and role |
| `LightCurveUnavailable: disk is below FREE_SPACE_FLOOR_GIB` | floor set above actual free space | lower `FREE_SPACE_FLOOR_GIB` in `.env` |
| every curve "Skipping light curve" | transform raises `ValueError` for all input, or no network | run the transform on one curve in-process (`num_workers=0`) |
| `RuntimeError: every light curve in this batch was unavailable` | a whole batch skipped | same as above; also check `cache_info()` and connectivity |
| `TypeError: Experiment.__init__() got an unexpected keyword` | typo or removed field in a TOML | compare against `Experiment` fields |
| `FileExistsError` on `--output` | run directory exists | pick a new name; runs are never overwritten |
| `mlflow` connection refused | no tracking server | start one (section 2) or set `MLFLOW_TRACKING_URI` |
| `RuntimeError: Another MAST inventory job is active` | a sync is running or crashed holding the lock | check `systemctl --user status astro-mast.service`; the lock releases when the process exits |
| `non-finite loss at step N` | learning rate too high, or all-NaN input | lower `learning_rate`, check `mask.any()` per row |
| exceptions inside a transform are hard to read | they surface from a DataLoader worker process | set `workers = 0` in the TOML (or `num_workers=0`) while debugging |
| cached `.npz` fails with `TypeError` after a `LightCurve` field change | stale cache files | wipe `ASTRO_DATA_DIR/lightcurves/*.npz` or default the field |

## 8. Known gaps

Things a developer should know are *not* there yet; good first contributions.

- **Test coverage is thin and the file is currently deleted in the working tree.**
  `tests/test_lab.py` covers the cache, dataset/collate, metrics, `split_of` and the
  `lab` CLI, but nothing in `preprocessing.py`, `labels.py`, `baselines.py`, `models/`
  or `experiment.py`. Their pure functions (`transit_times`, `observed_transits`,
  `predicted_snr`, `bin_to_grid`, `detrend`, `span_mask`, `masked_reconstruction_loss`,
  `select_tables`) need no database or network and are the natural next tests.
- **No lint configuration.** `uvx ruff check src` currently reports 18 findings, most
  auto-fixable. A `[tool.ruff]` section in `pyproject.toml` with the agreed line length
  would make the rule set explicit.
- **`scipy` is used but not declared.** `preprocessing.py` imports
  `scipy.ndimage.median_filter`; scipy arrives only as a transitive dependency of mlflow.
  `uv add "scipy>=1.14"` makes it explicit.
- **Binary classification is assumed** in `select_tables`, `loss_for` and the ranking
  metrics; see the *Labels* recipe for what multi-class would touch.
- **Schema changes are forward-only.** There is no mechanism for dropping or renaming
  columns beyond editing the database by hand.
