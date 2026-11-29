"""Curves on disk: which light curves exist, downloading them, and reading one.

    build_index(first_sector, last_sector)   list every 2-minute light curve MAST holds
    load_index()                             that list: filename, tic_id, sector, split
    download(rows)                           download the listed curves that are not on disk
    is_on_disk(rows)                         which listed curves are on disk
    read_curve(sector, tic_id, columns)      one curve, as numpy arrays; only the columns asked for

Everything lives under ASTRO_DATA_DIR (default /data/astro-data-lab/store):

    index.parquet                        the list of curves
    curves/s0001/25155310.parquet        one file per star and sector, about 0.4 MB

Downloading is the slow part (the network link is the limit, not this machine), so
curves are downloaded ahead of time and training only ever reads local files.
The measurements behind this are in docs/adr/0002-storage-and-read-path.md.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from astropy.io import fits

MAST_FILE_LIST = "https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_{sector}_lc.sh"
PUBLIC_S3_FILE = "https://stpubdata.s3.us-east-1.amazonaws.com/tess/public/tid/s{sector:04d}/{a}/{b}/{c}/{d}/{filename}"
MAST_FILE = "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:TESS/product/{filename}"

# tess<date>-s<4-digit sector>-<16-digit star ID>-<4 digits>-s_lc.fits
LIGHT_CURVE_FILENAME = re.compile(r"tess\d+-s(\d{4})-(\d{16})-\d{4}-s_lc\.fits")

# Name used here: column in the TESS light-curve file.
TESS_COLUMNS = {
    "time": "TIME",                  # BTJD days (BJD - 2457000); NaN where TESS has no timestamp
    "flux": "PDCSAP_FLUX",           # electrons/s, instrument systematics removed
    "flux_err": "PDCSAP_FLUX_ERR",
    "sap_flux": "SAP_FLUX",          # electrons/s, before systematics removal
    "background": "SAP_BKG",         # electrons/s, the sky background that was subtracted
    "centroid_col": "MOM_CENTR1",    # pixels; a shift during a dip points to a neighbouring star
    "centroid_row": "MOM_CENTR2",
    "quality": "QUALITY",            # bit flags per reading; 0 = no known problem
}

SPLIT_OF_LAST_DIGIT = ("train",) * 8 + ("validation", "test")   # 80% / 10% / 10% of stars


@dataclass(frozen=True)
class Curve:
    """One star observed for one sector: about 27 days of readings, one every 2 minutes.

    A column that was not asked for when reading is None.
    """
    tic_id: int
    sector: int
    time: np.ndarray | None = None
    flux: np.ndarray | None = None
    flux_err: np.ndarray | None = None
    sap_flux: np.ndarray | None = None
    background: np.ndarray | None = None
    centroid_col: np.ndarray | None = None
    centroid_row: np.ndarray | None = None
    quality: np.ndarray | None = None


def data_folder() -> Path:
    return Path(os.environ.get("ASTRO_DATA_DIR", "/data/astro-data-lab/store"))


def sector_folder(sector: int) -> Path:
    return data_folder() / "curves" / f"s{int(sector):04d}"


def curve_path(sector: int, tic_id: int) -> Path:
    return sector_folder(sector) / f"{int(tic_id)}.parquet"


def split_of(tic_id: int) -> str:
    """train, validation or test. Fixed per star, so every sector of a star is on the same side."""
    digest = hashlib.md5(str(int(tic_id)).encode()).hexdigest()
    return SPLIT_OF_LAST_DIGIT[int(digest[:8], 16) % 10]


# ---------------------------------------------------------------- the list of curves

def build_index(first_sector: int, last_sector: int) -> pd.DataFrame:
    """Read MAST's file list for each sector (about 3 MB each) and write index.parquet."""
    per_sector = []
    for sector in range(first_sector, last_sector + 1):
        response = requests.get(MAST_FILE_LIST.format(sector=sector), timeout=(20, 180))
        response.raise_for_status()
        listed = curves_listed_in(response.text, sector)
        print(f"sector {sector}: {len(listed):,} light curves", flush=True)
        per_sector.append(listed)

    index = pd.concat(per_sector, ignore_index=True)
    split_per_star = {tic_id: split_of(tic_id) for tic_id in index.tic_id.unique()}
    index["split"] = index.tic_id.map(split_per_star)

    data_folder().mkdir(parents=True, exist_ok=True)
    unfinished = data_folder() / "index.parquet.part"
    index.to_parquet(unfinished, index=False)
    unfinished.replace(data_folder() / "index.parquet")
    return index


def curves_listed_in(file_list: str, sector: int) -> pd.DataFrame:
    """The light curves named in one of MAST's per-sector file lists: filename, tic_id, sector."""
    filenames = sorted({match.group(0) for match in LIGHT_CURVE_FILENAME.finditer(file_list)})
    if not filenames:
        raise RuntimeError(f"sector {sector}: the MAST file list names no light curves")
    listed = pd.DataFrame({"filename": filenames})
    sector_and_star = listed.filename.str.extract(LIGHT_CURVE_FILENAME)
    listed["tic_id"] = sector_and_star[1].astype("int64")
    listed["sector"] = sector_and_star[0].astype("int16")
    if (listed.sector != sector).any() or listed.tic_id.duplicated().any():
        raise RuntimeError(f"sector {sector}: unexpected file names in the MAST file list")
    return listed


def load_index() -> pd.DataFrame:
    path = data_folder() / "index.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `lab index` first")
    return pd.read_parquet(path)


def is_on_disk(rows: pd.DataFrame) -> np.ndarray:
    """True for each row (sector, tic_id) whose curve file exists. Lists each sector folder once."""
    on_disk = set()
    for sector in rows.sector.unique():
        folder = sector_folder(sector)
        if not folder.is_dir():
            continue
        for entry in os.scandir(folder):
            if entry.name.endswith(".parquet"):
                on_disk.add((int(sector), int(entry.name.removesuffix(".parquet"))))
    wanted = zip(rows.sector.tolist(), rows.tic_id.tolist())
    return np.array([pair in on_disk for pair in wanted], dtype=bool)


# ---------------------------------------------------------------- download

def download(rows: pd.DataFrame, simultaneous_downloads: int = 8, min_free_gib: float = 50.0) -> dict:
    """Download the rows that are not on disk yet. Safe to stop and rerun, and to run while training.

    More than about 8 simultaneous downloads was slower when measured, because the
    network link is the limit (docs/evidence).
    """
    data_folder().mkdir(parents=True, exist_ok=True)
    missing = rows[~is_on_disk(rows)]
    print(f"{len(rows):,} curves requested, {len(rows) - len(missing):,} already on disk, "
          f"{len(missing):,} to download", flush=True)
    summary = {"requested": len(rows), "downloaded": 0, "failed": 0, "received_bytes": 0, "seconds": 0.0,
               "simultaneous_downloads": simultaneous_downloads}
    if missing.empty:
        return summary

    def stop_if_disk_is_nearly_full() -> None:
        if shutil.disk_usage(data_folder()).free < min_free_gib * 1024**3:
            raise RuntimeError(f"less than {min_free_gib} GiB free under {data_folder()}; not downloading")

    stop_if_disk_is_nearly_full()
    failures = []
    started = time.monotonic()
    last_report = started
    pool = ThreadPoolExecutor(simultaneous_downloads)
    try:
        results = pool.map(download_one_curve, missing.filename.tolist(), missing.sector.tolist(),
                           missing.tic_id.tolist())
        for finished, (received_bytes, error) in enumerate(results, start=1):
            summary["received_bytes"] += received_bytes
            if error is None:
                summary["downloaded"] += 1
            else:
                failures.append(error)
            now = time.monotonic()
            if now - last_report > 30 or finished == len(missing):
                last_report = now
                curves_per_second = finished / (now - started)
                megabytes_per_second = summary["received_bytes"] / (now - started) / 1e6
                minutes_left = (len(missing) - finished) / curves_per_second / 60
                print(f"  {finished:,}/{len(missing):,} | {megabytes_per_second:.1f} MB/s | "
                      f"{curves_per_second:.1f} curves/s | {len(failures)} failed | "
                      f"about {minutes_left:.0f} min left", flush=True)
                stop_if_disk_is_nearly_full()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)   # on Ctrl-C, drop the downloads not yet started
        summary["failed"] = len(failures)
        summary["seconds"] = round(time.monotonic() - started, 1)
        summary["finished_utc"] = time.strftime("%Y-%m-%d %H:%M", time.gmtime())
        with (data_folder() / "download_log.jsonl").open("a") as log:
            log.write(json.dumps(summary) + "\n")
    for error in failures[:10]:
        print("  failed:", error, flush=True)
    return summary


def download_one_curve(filename: str, sector: int, tic_id: int) -> tuple[int, str | None]:
    """Download one TESS file into memory and store the columns we keep.

    Returns (bytes received, None) on success or (bytes received, error message) after
    six attempts, alternating between the public S3 copy and MAST itself.
    """
    urls = download_urls(filename, sector, tic_id)
    received_bytes = 0
    error = None
    for attempt in range(6):
        url = urls[attempt % len(urls)]
        try:
            response = http_session().get(url, timeout=(20, 120))
            response.raise_for_status()
            received_bytes += len(response.content)
            table = fits_to_table(response.content, sector, tic_id)
            write_curve_file(table, curve_path(sector, tic_id))
            return received_bytes, None
        except (requests.RequestException, OSError, KeyError, ValueError) as problem:
            error = f"{filename}: {type(problem).__name__}: {problem}"
            time.sleep(1 + attempt // 2)
    return received_bytes, error


def download_urls(filename: str, sector: int, tic_id: int) -> list[str]:
    """Where one file can be fetched from, fastest first: the public S3 copy, then MAST."""
    digits = f"{tic_id:016d}"
    s3 = PUBLIC_S3_FILE.format(sector=sector, a=digits[:4], b=digits[4:8], c=digits[8:12], d=digits[12:],
                               filename=filename)
    return [s3, MAST_FILE.format(filename=filename)]


_per_thread = threading.local()


def http_session() -> requests.Session:
    """One connection pool per download thread (a requests.Session must not be shared between threads)."""
    if not hasattr(_per_thread, "session"):
        _per_thread.session = requests.Session()
    return _per_thread.session


def fits_to_table(content: bytes, sector: int, tic_id: int) -> pa.Table:
    """The columns we keep from one TESS light-curve file, with values and types unchanged."""
    with fits.open(io.BytesIO(content), memmap=False) as file:
        header = file[0].header
        readings = file["LIGHTCURVE"].data
        if int(header["TICID"]) != tic_id or int(header["SECTOR"]) != sector:
            raise ValueError(f"the file is TIC {header['TICID']} sector {header['SECTOR']}, "
                             f"expected TIC {tic_id} sector {sector}")
        columns = {}
        for name, tess_name in TESS_COLUMNS.items():
            values = np.asarray(readings[tess_name])
            columns[name] = values.astype(values.dtype.newbyteorder("="))   # FITS stores big-endian
    return pa.table(columns)


def write_curve_file(table: pa.Table, path: Path) -> None:
    """Write one curve so that a reader never sees a half-written file.

    zstd compression with byte-stream-split takes about a third of the space of plain
    arrays and reads just as fast (docs/evidence).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    float_columns = [field.name for field in table.schema if pa.types.is_floating(field.type)]
    unfinished = path.with_suffix(f".{threading.get_ident()}.part")
    pq.write_table(table, unfinished, compression="zstd", use_dictionary=False,
                   use_byte_stream_split=float_columns)
    unfinished.replace(path)


# ---------------------------------------------------------------- read

def read_curve(sector: int, tic_id: int, columns: list[str] | None = None) -> Curve:
    """One curve from disk. Raises FileNotFoundError if it has not been downloaded.

    `columns` names the columns to read (default: all of TESS_COLUMNS). Ask only for what
    you use: the disk is what limits reading speed, and the three columns preprocessing
    needs are a fifth of the file (docs/evidence).
    """
    columns = list(TESS_COLUMNS) if columns is None else list(columns)
    # One thread: batches are prepared by many worker processes, each reading one file at a time.
    table = pq.read_table(curve_path(sector, tic_id), columns=columns, use_threads=False)
    arrays = {name: table.column(name).to_numpy() for name in columns}
    return Curve(tic_id=int(tic_id), sector=int(sector), **arrays)
