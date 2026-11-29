# 0001: Clean rebuild, and what was kept

Status: accepted
Date: 2026-11-29

## Context

The first version worked but could not be followed: 11 modules at one level, one
20-setting class mixing data, model and optimiser, and no record of why anything was
done. Nothing measured about the data was written down in the repository. It also kept
a PostgreSQL database and two weekly timers running just to know which files exist.

The first version is preserved at the git tag `archive-2026-11-28`.

## Decision

Rebuild from an empty package around three rules:

1. **Three areas and one recipe folder beside each piece of code that reads recipes**:
   `data/`, `models/`, `training/`. File and folder names say what is inside.
2. **Every decision has a record here; every measured claim links to `docs/evidence/`.**
3. **A run is one experiment recipe, started by one command, recorded in MLflow.**

Carried over, as ideas and tested arithmetic rather than files:

| Kept | Where it lives now | Checked by |
|---|---|---|
| Detrend, bin and noise-normalise arithmetic | `preprocessing_steps_and_batching.py` | Output identical to the first version on three reference curves |
| Transit timing, coverage and signal-to-noise arithmetic | `catalogue_signal_labels.py` | Same numbers as the first version to 6 decimal places |
| Split by star (80/10/10 from a hash of the star ID) | `light_curve_download_and_storage.py` | Same star lands in the same split |
| Transformer encoder that treats gaps as information | `models/` | Component tests |
| Ranking metrics and the Box Least Squares baseline | `evaluation_metrics_and_baselines.py` | Hand-worked values |

Dropped: PostgreSQL and the sync code, the two weekly timers, the `.npz` cache, TOML
experiment files, the notebooks.

## Consequences

- No database, no `.env`, no scheduled jobs. The curve list is rebuilt with `lab index`; catalogues are dated Parquet snapshots.
- The change history of catalogue entries that the database kept is no longer recorded. Dated snapshots can be compared instead.
- The old PostgreSQL database, the old cache under `/data/astro-data-lab/lightcurves` and the old label file were left in place and are no longer used.
- New labels agree with the old on every one of the 1,818 old positives ([transit labels report](../evidence/)).

## Alternatives

- **Restructure in place.** Rejected by the project owner: too much to untangle, and the result would still carry the database.
- **Keep PostgreSQL for metadata.** MAST's per-sector file lists give exactly the counts the database held (15,889 and 19,992 curves for sectors 1 and 32; see the [planning probes](../evidence/2026-11-28_planning_probes_before_the_rebuild/)), so the database added upkeep without adding information.
