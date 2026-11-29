# Architecture decision records

One short file per decision that shaped this codebase. Read them in order to see why it
looks the way it does. Change a decision by adding a new record that supersedes the old one.

| # | Decision | Status |
|---|---|---|
| [0001](0001-clean-rebuild-and-what-was-kept.md) | Clean rebuild; what was kept from the first version | accepted |
| [0002](0002-parquet-storage-and-download-ahead.md) | One Parquet file per curve; download ahead, train from local files | accepted |
| [0003](0003-what-a-transit-label-means.md) | What a transit label means, and which tasks the labels support | accepted for the transit task; other tasks proposed |
| [0004](0004-input-representation-as-ordered-steps.md) | The model input is an ordered list of preprocessing steps in a recipe | accepted |
| [0005](0005-experiments-as-recipes-recorded-in-mlflow.md) | An experiment is a recipe; MLflow records every run | accepted |
| [0006](0006-models-from-interchangeable-components.md) | Models are built from interchangeable components | accepted |
| [0007](0007-pretraining-objective-and-input.md) | Pretraining objective and input representation | proposed |

## Format

```
# NNNN: Title
Status: proposed | accepted | superseded by NNNN
Date:

## Context        what forced a decision, with links to docs/evidence/
## Decision       what we do
## Consequences   what follows, including what gets harder
## Alternatives   what was considered and why not
```

Every number in a record links to a report in [../evidence/](../evidence/).
