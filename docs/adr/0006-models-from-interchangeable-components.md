# 0006: Models are built from interchangeable components

Status: accepted
Date: 2026-11-29

## Context

The plan is to compare input frontends, backbones and pretraining objectives, and later
to add finetuning heads for more tasks. Each should be replaceable without touching the
others or the training loop.

## Decision

Four kinds of component, one folder each under `models/`, one file per component:

| Folder | Turns | Exists now |
|---|---|---|
| `frontends/` | model input -> tokens | `patch_embedding` |
| `backbones/` | tokens -> encoded tokens | `transformer` |
| `pretraining_objectives/` | encoder -> pretraining loss | `masked_autoencoder` |
| `finetuning_heads/` | encoder -> classifier | `attention_pooling_classifier` |

- An **encoder** is one frontend followed by one backbone, named in an architecture recipe.
- Each folder's `__init__.py` states the interface its components must have.
- `model_assembly_from_recipes.py` lists every component by name. Adding one is a new file plus one line there. A component's settings in a recipe go straight to its `__init__`.
- Objectives and heads share one call: `model(values, observed, labels) -> (loss, baseline_loss)`. The training loop does not know which it is running.
- `skill = 1 - loss / baseline_loss` means the same for every objective: 0 is no better than a trivial prediction.
- A backbone must not let absent tokens influence present ones. That is what makes hiding tokens a fair test; a component test checks it.
- A frontend tells a pretraining objective what to rebuild (`reconstruction_targets`), so the masked autoencoder does not assume patches.

The transformer backbone removes absent tokens before it runs, so with 75% of tokens
hidden it does about a quarter of the work.

## Consequences

- A WavLM-style or JEPA-style objective is one file in `pretraining_objectives/`.
- A spectrogram frontend is one file in `frontends/`, plus a preprocessing step ([0004](0004-input-representation-as-ordered-steps.md)).
- More small files in `models/` than a single module would have. Each holds one idea.

## Alternatives

- **One `model.py`.** The first draft: shorter, but a new frontend or objective meant editing a shared file.
- **A folder per whole architecture.** Would duplicate the backbone across architectures that differ only in frontend.
