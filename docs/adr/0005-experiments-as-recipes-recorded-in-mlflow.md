# 0005: An experiment is a recipe; MLflow records every run

Status: accepted
Date: 2026-11-29

## Context

A foundation model needs two stages (pretrain, then finetune) and many comparisons.
Each must be repeatable from what was written down, and startable from the command line.

## Decision

Four kinds of recipe, each in a folder beside the code that reads it:

| Folder | Holds |
|---|---|
| `data/curve_selection_recipes/` | Which curves; what counts as a positive |
| `data/input_representation_recipes/` | Preprocessing steps in order |
| `models/architecture_recipes/` | One frontend and one backbone |
| `training/experiment_recipes/` | One run: names one of each above, plus its objective or head, training and evaluation settings |

- `lab run <experiment> [path.to.setting=value ...]` starts a run. Overrides apply to that run only.
- An experiment sets exactly one of `pretraining_objective` and `finetuning_head`; that decides the stage. `start_from` names a finished run whose encoder is loaded first.
- Settings are checked when loaded. A setting that does not exist, or a combination that cannot work, stops the run before any data is read.
- No configuration framework: recipes are plain YAML read into small classes in `recipe_settings_and_loading.py`.
- Each run writes `run.yaml` (all resolved settings, the git commit, hashes of the curve index and label table), `metrics.jsonl`, `last.pt` and `best.pt` to its folder, and the same settings, metrics and best checkpoint to MLflow.
- A run stops at the start if MLflow cannot be reached.
- Validation is scored every epoch. The test split is read only by `lab evaluate --split test`.

## Consequences

- Any result can be traced to its exact settings, code and data.
- Training and evaluation settings live in the experiment file, so there is no separate folder of training recipes to keep in step. The cost: two experiments that share training settings repeat them.
- MLflow being down blocks training. That is deliberate: an unrecorded run is worth little.

## Alternatives

- **Six recipe folders (data, input, model, training, evaluation, runs).** The first draft. Too many places to look; training and evaluation settings are short and belong with the run.
- **Hydra or OmegaConf.** Powerful, but a second language to learn for what is here about 150 lines.
- **Run folder only, no MLflow.** Loses the side-by-side comparison of runs.
