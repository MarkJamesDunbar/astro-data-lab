# Astro Data Lab

Download TESS light curves, turn them into model input from a recipe, pretrain a
foundation model on them, and finetune it to find transits. Every run is defined by one
small YAML file and started with one command.

What the data can and cannot support is in [docs/DATA.md](docs/DATA.md). Why the code
looks the way it does is in [docs/adr/](docs/adr/).

## The commands

```sh
uv sync                                                   # once: install

uv run lab index                                          # list every light curve MAST holds (sectors 1-32)
uv run lab download sectors_01_32_catalogued_stars_unlabelled     # download the curves a selection names
uv run lab labels                                         # check every catalogued signal against every curve
uv run lab audit                                          # write evidence reports to docs/evidence/

uv run lab run pretrain_masked_autoencoder_on_flux_with_stellar_variability
uv run lab run finetune_transit_classifier_from_pretrained_encoder
uv run lab evaluate finetune_transit_classifier_from_pretrained_encoder --split test

uv run lab recipes                                        # list every recipe by name
```

Change any setting for one run without editing a file:

```sh
uv run lab run pretrain_masked_autoencoder_on_flux_with_stellar_variability \
    name=shorter-trial training.epochs=1 pretraining_objective.mask_ratio=0.5
```

Data lives under `ASTRO_DATA_DIR` (default `/data/astro-data-lab/store`). Every run is
recorded by the MLflow server at `MLFLOW_TRACKING_URI` (default `http://127.0.0.1:5000`);
a run stops at the start if the server cannot be reached.

## Layout

Recipes (YAML) sit in a folder beside the code that reads them.

```
src/astro_data_lab/
  command_line_interface.py              the `lab` commands
  recipe_settings_and_loading.py         every setting that exists; loads the recipes

  data/
    light_curve_download_and_storage.py  list, download and read curves (one Parquet file each)
    catalogue_signal_labels.py           catalogues -> every signal measured in every curve
    curve_selection_and_labelling.py     recipe -> which curves, their labels, curves per epoch
    curve_selection_recipes/               which sectors and stars; what counts as a positive
    preprocessing_steps_and_batching.py  preprocessing steps; curves -> batches
    input_representation_recipes/          ordered preprocessing steps = what the model sees
    data_evidence_reports.py             `lab audit`

  models/
    model_assembly_from_recipes.py       every component by name; recipe -> model
    architecture_recipes/                  one frontend + one backbone
    frontends/                           model input -> tokens
    backbones/                           tokens -> encoded tokens
    pretraining_objectives/              encoder -> pretraining loss
    finetuning_heads/                    encoder -> classifier

  training/
    training_loop_and_run_records.py     `lab run`: the loop, checkpoints, MLflow
    evaluation_metrics_and_baselines.py  `lab evaluate`: metrics with intervals, linear probe, BLS
    experiment_recipes/                    one file = one run

tests/     docs/adr/     docs/evidence/     docs/DATA.md     docs/GLOSSARY.md
```

## One experiment, one file

```yaml
# training/experiment_recipes/finetune_transit_classifier_from_pretrained_encoder.yaml
start_from: pretrain_masked_autoencoder_on_flux_with_stellar_variability
curve_selection: sectors_01_32_transit_labels                       # data/curve_selection_recipes/
input_representation: flux_with_stellar_variability_10min_bins      # data/input_representation_recipes/
architecture: transformer_256_wide_12_deep_with_160_minute_patches  # models/architecture_recipes/

finetuning_head:
  name: attention_pooling_classifier

training:
  epochs: 4
  learning_rate: 5.0e-5

evaluation:
  false_positive_rates: [0.01, 0.05]
```

An experiment names one recipe from each of the three other folders, sets either a
`pretraining_objective` or a `finetuning_head`, and holds its own training and evaluation
settings. A setting that does not exist is an error, so a typo never silently does nothing.

## Where to change what

| To | Do this |
|---|---|
| Train on different curves or change what counts as a positive | Add a file to `data/curve_selection_recipes/` |
| Change what the model sees | Add a file to `data/input_representation_recipes/` listing the steps in order |
| Add a preprocessing step | Write a function in `preprocessing_steps_and_batching.py`, add it to `STEPS` |
| Change the model's size | Add a file to `models/architecture_recipes/` |
| Add a frontend, backbone, pretraining objective or finetuning head | Write one file in its folder under `models/`, add one line to `model_assembly_from_recipes.py` |
| Define a new run | Add a file to `training/experiment_recipes/` |
| Add a measurement of the data | Write a function in `data_evidence_reports.py`, add it to `REPORTS` |

Each `models/` folder has an `__init__.py` that states the interface a component must have.

## What a run leaves behind

`ASTRO_DATA_DIR/runs/<name>/` holds `run.yaml` (every setting, the git commit, hashes of
the curve index and the label table), `metrics.jsonl`, `last.pt` (to resume with
`--resume`) and `best.pt`. The same settings, metrics and best checkpoint are in MLflow.
The test split is read only by `lab evaluate --split test`.

## Three curves worth opening

All are in sector 1 and saved under `tests/reference_light_curves/`.

| Curve | Why |
|---|---|
| TIC 25155310, TOI-114.01, a known planet | Eight transits 3.29 days apart, each 6,200 to 7,500 ppm deep. Label 1. |
| TIC 30037565, TOI-1209.01, a candidate | One 356 ppm transit in the sector, too shallow for this curve's noise. Left out. |
| TIC 8196173, in no catalogue | A "negative" with a 1,224 ppm single-bin dip beside a gap. Label 0. |

```python
from astro_data_lab.data.light_curve_download_and_storage import read_curve
from astro_data_lab.data.preprocessing_steps_and_batching import build_preprocessing
from astro_data_lab.recipe_settings_and_loading import load_input_representation

curve = read_curve(sector=1, tic_id=25155310)
preprocess = build_preprocessing(load_input_representation("flux_detrended_10min_bins"))
model_input = preprocess(curve)      # 4096 numbers, NaN where there is no data
```

## Tests

```sh
uv run python -m unittest discover tests
```

No network, GPU, MLflow or downloaded data is needed. The first version of this project
is at the git tag `archive-2026-11-28`.
