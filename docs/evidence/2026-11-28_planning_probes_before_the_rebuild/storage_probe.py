"""Read-only planning probe: is the on-disk format efficient, and what does a warm read cost?

Run from the repository root:  .venv/bin/python -B <this file>

Every alternative format is written to memory only. Nothing is written to disk or downloaded.
"""
from __future__ import annotations

import io
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path.cwd()
sys.path.insert(0, str(REPO / "src"))
DATA = Path("/data/astro-data-lab")
COLUMNS = ("time", "flux", "flux_err", "sap_flux", "quality")


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def timed(function, repeats: int = 1):
    start = time.perf_counter()
    for _ in range(repeats):
        result = function()
    return result, (time.perf_counter() - start) / repeats


def milliseconds(function) -> float:
    return 1e3 * timed(function, repeats=3)[1]


def load_sample(count: int = 100) -> list[tuple[Path, dict]]:
    names = sorted(entry.name for entry in os.scandir(DATA / "lightcurves") if entry.name.endswith(".npz"))
    random.Random(1).shuffle(names)
    sample = []
    for name in names[:count]:
        path = DATA / "lightcurves" / name
        with np.load(path, allow_pickle=False) as saved:
            sample.append((path, {key: saved[key] for key in saved.files}))
    return sample


def per_curve_formats(sample) -> None:
    section("A. one file per curve: size and read time (mean over the sample)")
    rows = []
    for path, arrays in sample:
        raw = path.read_bytes()
        row = {"npz_now_kb": len(raw) / 1e3}
        row["npz_now_ms"] = milliseconds(lambda: {k: v for k, v in np.load(io.BytesIO(raw), allow_pickle=False).items()})

        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        packed = buffer.getvalue()
        row["npz_zlib_kb"] = len(packed) / 1e3
        row["npz_zlib_ms"] = milliseconds(lambda: {k: v for k, v in np.load(io.BytesIO(packed), allow_pickle=False).items()})

        table = pa.table({key: arrays[key] for key in COLUMNS})
        for name, options in (("parquet_zstd", {"compression": "zstd"}),
                              ("parquet_zstd_split", {"compression": "zstd", "use_dictionary": False,
                                                      "use_byte_stream_split": ["time", "flux", "flux_err", "sap_flux"]})):
            sink = io.BytesIO()
            pq.write_table(table, sink, **options)
            data = sink.getvalue()
            row[f"{name}_kb"] = len(data) / 1e3
            row[f"{name}_ms"] = milliseconds(lambda: {c: col.to_numpy() for c, col in
                                                      zip(COLUMNS, pq.read_table(io.BytesIO(data)).columns)})
            restored = pq.read_table(io.BytesIO(data))
            assert all(np.array_equal(restored[c].to_numpy(), arrays[c], equal_nan=True) for c in COLUMNS), "not lossless"
        for key in COLUMNS:
            buffer = io.BytesIO()
            np.savez_compressed(buffer, x=arrays[key])
            row[f"zlib_ratio_{key}"] = len(buffer.getvalue()) / arrays[key].nbytes
        rows.append(row)
    table = pd.DataFrame(rows).mean()
    for name in ("npz_now", "npz_zlib", "parquet_zstd", "parquet_zstd_split"):
        print(f"  {name}: {table[name + '_kb']:.0f} kB per curve, {table[name + '_ms']:.2f} ms to read "
              f"| size vs now {table[name + '_kb'] / table['npz_now_kb']:.2f}")
    print("  compressed size as a share of raw, per column:",
          ", ".join(f"{key} {table['zlib_ratio_' + key]:.2f}" for key in COLUMNS))


def shard_format(sample) -> None:
    section("B. many curves per Parquet file (one row per curve, list columns)")
    table = pa.table({
        "tic_id": pa.array([int(a["tic_id"]) for _, a in sample], pa.int64()),
        "sector": pa.array([int(a["sector"]) for _, a in sample], pa.int16()),
        **{key: pa.array([a[key] for _, a in sample]) for key in COLUMNS},
    })
    for rows_per_group, split in ((1, False), (1, True), (16, True)):
        sink = io.BytesIO()
        pq.write_table(table, sink, compression="zstd", row_group_size=rows_per_group, use_dictionary=False,
                       use_byte_stream_split=split)
        data = sink.getvalue()
        reader = pq.ParquetFile(io.BytesIO(data))
        order = list(range(reader.num_row_groups))
        random.Random(2).shuffle(order)
        start = time.perf_counter()
        for group in order[:50]:
            columns = reader.read_row_group(group)
            _ = [np.asarray(columns[key][0].values) for key in COLUMNS]
        one = (time.perf_counter() - start) / min(50, len(order))
        _, whole = timed(lambda: pq.read_table(io.BytesIO(data)))
        print(f"  {rows_per_group} curve(s) per row group, byte-stream-split {split}: {len(data) / len(sample) / 1e3:.0f} kB per curve | "
              f"one random curve {1e3 * one:.2f} ms | whole file in order {1e3 * whole / len(sample):.2f} ms per curve")


def step_costs(sample) -> None:
    section("C. what the CPU spends per curve once the file is local")
    from astro_data_lab.lightcurves import LightCurve
    from astro_data_lab.preprocessing import bin_to_grid, clean, detrend, model_input

    costs = {"read npz": [], "clean": [], "detrend (1-day running median)": [], "bin to 10 minutes": [],
             "model_input total": []}
    sizes = []
    for path, arrays in sample[:60]:
        _, seconds = timed(lambda: {k: v for k, v in np.load(path, allow_pickle=False).items()})
        costs["read npz"].append(seconds)
        fields = dict(arrays)
        curve = LightCurve(data_uri=path.name, tic_id=int(fields.pop("tic_id")), sector=int(fields.pop("sector")), **fields)
        try:
            (time_, flux), seconds = timed(lambda: clean(curve))
            costs["clean"].append(seconds)
            detrended, seconds = timed(lambda: detrend(time_, flux))
            costs["detrend (1-day running median)"].append(seconds)
            _, seconds = timed(lambda: bin_to_grid(time_, detrended, start=float(time_[0])))
            costs["bin to 10 minutes"].append(seconds)
            output, seconds = timed(lambda: model_input(curve))
            costs["model_input total"].append(seconds)
            sizes.append(output.nbytes)
        except ValueError:
            continue
    for name, values in costs.items():
        print(f"  {name}: {1e3 * np.mean(values):.2f} ms (median {1e3 * np.median(values):.2f})")
    per_curve = np.mean(costs["read npz"]) + np.mean(costs["model_input total"])
    print(f"  read + model_input: {1e3 * per_curve:.1f} ms per curve on one core -> about {1 / per_curve:.0f} curves/s per core")
    print(f"  model input size: {np.mean(sizes) / 1e3:.1f} kB per curve; all 627,380 manifest curves: "
          f"{627380 * np.mean(sizes) / 1e9:.1f} GB")


def table_formats() -> None:
    section("D. tables: the label snapshot as CSV and as Parquet")
    path = DATA / "labels" / "verified.csv"
    frame, csv_seconds = timed(lambda: pd.read_csv(path))
    sink = io.BytesIO()
    frame.to_parquet(sink, compression="zstd", index=False)
    data = sink.getvalue()
    _, parquet_seconds = timed(lambda: pd.read_parquet(io.BytesIO(data)))
    _, column_seconds = timed(lambda: pd.read_parquet(io.BytesIO(data), columns=["data_uri", "label", "split"]))
    print(f"  CSV: {path.stat().st_size / 1e6:.1f} MB, {csv_seconds:.2f} s to read")
    print(f"  Parquet (zstd): {len(data) / 1e6:.1f} MB, {parquet_seconds:.2f} s to read, "
          f"{column_seconds:.2f} s for three columns")


def directory_cost() -> None:
    section("E. cost of keeping every curve as its own file in one directory")
    start = time.perf_counter()
    count = total = 0
    for entry in os.scandir(DATA / "lightcurves"):
        if entry.name.endswith(".npz"):
            count += 1
            total += entry.stat().st_size
    seconds = time.perf_counter() - start
    print(f"  listing and sizing {count} files: {seconds:.2f} s ({total / 1e9:.1f} GB); "
          f"scaled to 627,380 files: about {seconds * 627380 / count:.0f} s per eviction check")


if __name__ == "__main__":
    print("probe run UTC:", time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "| pyarrow", pa.__version__)
    curves = load_sample()
    print("curves sampled:", len(curves))
    per_curve_formats(curves)
    shard_format(curves)
    step_costs(curves)
    table_formats()
    directory_cost()
