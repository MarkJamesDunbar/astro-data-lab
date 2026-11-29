"""Planning probe: is a cold read limited by the network link or by this machine?

Run from the repository root:  .venv/bin/python -B <this file>

Downloads about 190 public TESS light-curve files (about 360 MB) from the public S3
bucket into memory at three levels of concurrency, then discards them. Nothing is
written to disk.
"""
from __future__ import annotations

import io
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from astropy.io import fits

REPO = Path.cwd()
sys.path.insert(0, str(REPO / "src"))
LABELS = Path("/data/astro-data-lab/labels/verified.csv")
FILES_PER_LEVEL = 64
LEVELS = (8, 32, 64)
local = threading.local()


def fetch(url: str) -> tuple[bytes, float]:
    if not hasattr(local, "session"):
        local.session = requests.Session()
    start = time.perf_counter()
    response = local.session.get(url, timeout=(20, 120))
    response.raise_for_status()
    return response.content, time.perf_counter() - start


def main() -> None:
    from astro_data_lab.lightcurves import download_urls

    print("probe run UTC:", time.strftime("%Y-%m-%d %H:%M", time.gmtime()))
    uris = pd.read_csv(LABELS, usecols=["data_uri", "sector"])
    uris = uris[uris.sector == 20].sample(FILES_PER_LEVEL * len(LEVELS), random_state=0).data_uri.tolist()
    urls = [download_urls(uri)[0][0] for uri in uris]
    kept: list[bytes] = []
    print("\n=== A. download rate from the public S3 bucket, by number of simultaneous downloads ===")
    for level, start_index in zip(LEVELS, range(0, len(urls), FILES_PER_LEVEL)):
        batch = urls[start_index:start_index + FILES_PER_LEVEL]
        started = time.perf_counter()
        with ThreadPoolExecutor(level) as pool:
            results = list(pool.map(fetch, batch))
        elapsed = time.perf_counter() - started
        total = sum(len(body) for body, _ in results)
        seconds = [s for _, s in results]
        print(f"  {level} at once: {len(batch)} files, {total / 1e6:.0f} MB in {elapsed:.1f} s -> "
              f"{total / elapsed / 1e6:.1f} MB/s, {len(batch) / elapsed:.1f} curves/s | "
              f"per file median {np.median(seconds):.2f} s | {total / len(batch) / 1e6:.2f} MB per file")
        kept = [body for body, _ in results[:20]]

    print("\n=== B. CPU cost after the bytes arrive (one core, mean over 20 files) ===")
    parse, write, sizes = [], [], []
    for body in kept:
        start = time.perf_counter()
        with fits.open(io.BytesIO(body), memmap=False) as hdul:
            data = hdul["LIGHTCURVE"].data
            arrays = {"time": np.asarray(data["TIME"], np.float64), "flux": np.asarray(data["PDCSAP_FLUX"], np.float32),
                      "flux_err": np.asarray(data["PDCSAP_FLUX_ERR"], np.float32),
                      "sap_flux": np.asarray(data["SAP_FLUX"], np.float32),
                      "quality": np.asarray(data["QUALITY"], np.int32)}
            names = list(data.columns.names)
        parse.append(time.perf_counter() - start)
        start = time.perf_counter()
        sink = io.BytesIO()
        pq.write_table(pa.table(arrays), sink, compression="zstd", use_dictionary=False,
                       use_byte_stream_split=["time", "flux", "flux_err", "sap_flux"])
        write.append(time.perf_counter() - start)
        sizes.append(len(sink.getvalue()))
    print(f"  read five columns from FITS: {1e3 * np.mean(parse):.1f} ms | write compressed Parquet: "
          f"{1e3 * np.mean(write):.1f} ms | result {np.mean(sizes) / 1e3:.0f} kB")
    per_core = 1 / (np.mean(parse) + np.mean(write))
    print(f"  one core converts about {per_core:.0f} curves/s")
    print("  columns in the FITS table:", ", ".join(names))


if __name__ == "__main__":
    main()
