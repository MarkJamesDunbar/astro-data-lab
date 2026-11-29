# Planning probes, 28 and 29 November 2026

One-off scripts and their outputs, run before the rebuild to decide what to build.
They ran against the first version of this project (git tag `archive-2026-11-28`),
its `.npz` cache and its PostgreSQL database, so the scripts no longer run as they are.

| Files | What was measured |
|---|---|
| `data_probe.py`, `data_probe-2026-11-28.txt` | The old label file, the catalogue tables, and three curves in detail. |
| `storage_and_runs-2026-11-28.txt` | Cache size, earlier training results, earlier cold and warm throughput. |
| `orbit_probe.py`, `orbit_probe-2026-11-28.txt` | Usable days per sector, periods of known signals, sectors per star. |
| `storage_probe.py`, `storage_probe-2026-11-28.txt` | `.npz` against Parquet: size and read time; CPU cost per preprocessing step. |
| `network_probe.py`, `network_probe-2026-11-29.txt` | Download rate at 8, 32 and 64 simultaneous downloads; cost of converting a file. |
| `columns_probe.py`, `columns_probe-2026-11-29.txt` | Size per curve with and without background and centroid columns. |
| `mast_file_lists-2026-11-29.txt` | MAST's per-sector file lists against the old database's counts. |
| `hardware-2026-11-29.txt`, `mlflow-2026-11-29.txt` | Disk, CPU, RAM and GPU; why the MLflow server was down. |

Findings that shaped the rebuild:

- Cold reads are limited by the network link: 26.7 MB/s with 8 simultaneous downloads, 12.8 MB/s with 64.
- Parquet with zstd and byte-stream-split stores the same five columns in 34% of the space of `.npz`, losslessly.
- MAST's file lists give exactly the curve counts the old database held (15,889 for sector 1; 19,992 for sector 32).
- One sector holds a median of 24.9 days from first to last usable reading.
- The earlier masked-reconstruction pretraining reached a validation skill of 0.002 and did not help finetuning.
