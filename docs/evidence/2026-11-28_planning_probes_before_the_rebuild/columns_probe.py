"""Planning probe: what do the extra columns (background, centroid) cost per curve?

Run from the repository root:  uv run python -B <this file>
Downloads 24 sector-20 light curves into memory; writes nothing to disk.
"""
import io, time
import numpy as np, pyarrow as pa, pyarrow.parquet as pq, requests
from astropy.io import fits
from astro_data_lab.data import store

NAMES = """tess2019357164649-s0020-0000000004897275-0165-s_lc.fits""".split()
print("probe run UTC:", time.strftime("%Y-%m-%d %H:%M", time.gmtime()))
listing = requests.get(store.LIST_URL.format(sector=20), timeout=(20, 180)).text
names = sorted({m.group(0) for m in store.FILE_NAME.finditer(listing)})[::800][:24]
sets = {
    "five columns (time, flux, flux_err, sap_flux, quality)": ["TIME", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR", "SAP_FLUX", "QUALITY"],
    "+ background": ["TIME", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR", "SAP_FLUX", "QUALITY", "SAP_BKG"],
    "+ background + centroid (float64, as in the file)": ["TIME", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR", "SAP_FLUX", "QUALITY", "SAP_BKG", "MOM_CENTR1", "MOM_CENTR2"],
}
sizes = {key: [] for key in sets}
sizes["+ background + centroid stored as float32 (lossy)"] = []
dtypes = {}
for name in names:
    tic = name.split("-")[2]
    url = store.S3_URL.format(sector=20, a=tic[:4], b=tic[4:8], c=tic[8:12], d=tic[12:], name=name)
    with fits.open(io.BytesIO(requests.get(url, timeout=(20, 120)).content), memmap=False) as hdul:
        data = hdul["LIGHTCURVE"].data
        cols = {c: np.asarray(data[c]).astype(np.asarray(data[c]).dtype.newbyteorder("=")) for c in sets["+ background + centroid (float64, as in the file)"]}
    dtypes = {c: str(v.dtype) for c, v in cols.items()}
    def size(table):
        sink = io.BytesIO()
        floats = [f.name for f in table.schema if pa.types.is_floating(f.type)]
        pq.write_table(table, sink, compression="zstd", use_dictionary=False, use_byte_stream_split=floats)
        return len(sink.getvalue())
    for key, wanted in sets.items():
        sizes[key].append(size(pa.table({c: cols[c] for c in wanted})))
    lossy = dict(cols); lossy["MOM_CENTR1"] = cols["MOM_CENTR1"].astype(np.float32); lossy["MOM_CENTR2"] = cols["MOM_CENTR2"].astype(np.float32)
    sizes["+ background + centroid stored as float32 (lossy)"].append(size(pa.table(lossy)))
    lost = np.nanmax(np.abs(cols["MOM_CENTR1"] - lossy["MOM_CENTR1"]))
print("curves:", len(names), "| column types in the file:", dtypes)
for key, values in sizes.items():
    print(f"  {key}: {np.mean(values) / 1e3:.0f} kB per curve -> {627380 * np.mean(values) / 1e9:.0f} GB for 627,380 curves")
print(f"  float32 centroid rounding error on the last curve: up to {lost:.1e} pixels; "
      f"centroid scatter there: {np.nanstd(np.diff(cols['MOM_CENTR1'])) / np.sqrt(2):.1e} pixels")
