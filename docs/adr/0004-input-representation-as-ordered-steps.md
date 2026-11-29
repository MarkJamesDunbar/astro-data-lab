# 0004: The model input is an ordered list of preprocessing steps in a recipe

Status: accepted
Date: 2026-11-29

## Context

What the model sees decides what it can learn. The first version had one hard-coded
function. Trying a different input meant editing code, and nothing recorded which
input a result came from.

## Decision

An input representation is a YAML file in `data/input_representation_recipes/`:

```yaml
readings: {flux: pdcsap, drop_flagged: true}
steps:
  - relative_to_median
  - subtract_running_median: {window_days: 1.0}
  - average_into_bins: {minutes: 10, bins: 4096}
  - divide_by_scatter
  - clip: {lowest: -30, highest: 5}
```

- Each step is a plain function `(time, flux, **settings) -> (time, flux)` in `preprocessing_steps_and_batching.py`, listed in `STEPS`.
- Preprocessing runs on the fly while batches are built. Nothing preprocessed is stored, so changing a recipe needs no rebuild.
- The model receives `values` (batch, length) and `observed` (batch, length), where `observed` is false in gaps. A gap is never filled in.
- A step that cannot use a curve raises `ValueError`; the curve is left out of the batch and counted in the run's `skipped`.
- An unknown step or a misspelt setting is reported when the recipe is loaded, before any curve is read.
- Only the columns a recipe uses are read from disk ([0002](0002-parquet-storage-and-download-ahead.md)).

Two recipes exist: `flux_detrended_10min_bins` (the first version's input, reproduced
exactly) and `flux_with_stellar_variability_10min_bins` (no detrending).

## Consequences

- A result is tied to its input: the resolved recipe is saved with every run.
- Every recipe must contain an `average_into_bins` step, because models take a fixed-length input.
- A spectrogram, periodogram or scalogram would be a new step plus a frontend that accepts two-dimensional input ([0006](0006-models-from-interchangeable-components.md)). Neither exists yet.
- On-the-fly preprocessing costs CPU every epoch. Measured cost is in the [reading speed report](../evidence/).

## Alternatives

- **Store preprocessed arrays.** Faster per epoch, but every recipe change would need the whole store rebuilt, and it hides which recipe produced the stored data.
- **A general pipeline library.** More to learn than five small functions.
