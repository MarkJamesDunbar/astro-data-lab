# Evidence

Measurements of the data and of the pipeline. Decisions in [../adr/](../adr/) and claims in
[../DATA.md](../DATA.md) link here; a claim with no report behind it is an opinion.

## Reports written by `lab audit`

Each file is named `<date>_<what it measures>.md` and starts with what produced it:
the command, the code commit, and hashes of the curve index and the label table.

| Report | Question it answers |
|---|---|
| `what_data_exists` | How many curves and stars, how many sectors per star, which catalogued signals. |
| `orbit_lengths_one_sector_can_catch` | For known signals, how many transits actually land in one sector, by period. |
| `transit_labels_and_their_limits` | How many positives, why curves were left out, how counts move with the thresholds. |
| `how_clean_are_the_negatives` | How often a classical transit search fires on "empty" stars, and whether dips cluster in time. |
| `what_each_input_representation_keeps` | What each preprocessing recipe removes, and how predictable its output is. |
| `how_fast_curves_reach_the_model` | Curves per second from disk to batches, and download rates. |

Rerun them after a download, a catalogue refresh or a change to preprocessing:

```
lab audit                                     # all reports
lab audit transit_labels_and_their_limits     # one report
```

A rerun on a later date writes a new file and leaves earlier ones in place, so changes can be compared.

## Experiment results

`<date>_first_experiments.md` and later files of that kind record training runs: the
command, the MLflow run and the scores with their intervals.

## Planning probes

[2026-11-28_planning_probes_before_the_rebuild/](2026-11-28_planning_probes_before_the_rebuild/)
holds the one-off scripts and outputs that the rebuild was planned on. They ran against the
first version of this project (git tag `archive-2026-11-28`) and its PostgreSQL database, so
the scripts no longer run as they are. The `lab audit` reports replace them.
