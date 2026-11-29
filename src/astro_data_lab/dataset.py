"""Step 4: turn a table of labelled curves into PyTorch batches.

    LightCurveDataset(table, transform)  ->  dataset[i] = (transform(lightcurve), label)
    pad_collate(items)                   ->  (x, mask, y)
    map_curves(table, fn, workers)       ->  DataFrame of fn(lightcurve) for every row

`table` is any DataFrame with a `data_uri` column and an integer `label` column,
e.g. built from `load_curves()` and `load_tois()`.

`transform` is your preprocessing: a function from a `LightCurve` to a tensor
(or numpy array) of shape (readings,) or (channels, readings). NaN values mean
"no data here" (a gap) and become mask=False in the batch (see `pad_collate`).

Use with a normal DataLoader. Light curves download inside the DataLoader's worker
processes, so set `num_workers` to 8-16: downloads then run in parallel with
training. A curve that cannot be downloaded or read, or that `transform` rejects
with ValueError, is skipped (and counted in `dataset.skipped`), not fatal:

    loader = DataLoader(LightCurveDataset(table, transform), batch_size=32, shuffle=True,
                        num_workers=8, collate_fn=pad_collate)
    for x, mask, y in loader:
        ...
"""
from __future__ import annotations

from collections.abc import Callable
import warnings

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from astro_data_lab.lightcurves import LightCurve, LightCurveUnavailable, read_lightcurve


class LightCurveDataset(Dataset):
    def __init__(self, table: pd.DataFrame, transform: Callable[[LightCurve], torch.Tensor | np.ndarray],
                 label_column: str = "label") -> None:
        missing = {"data_uri", label_column} - set(table.columns)
        if missing:
            raise ValueError(f"table needs columns {sorted(missing)}")
        self.data_uris = table["data_uri"].tolist()
        self.labels = table[label_column].astype(int).tolist()
        self.transform = transform
        self.skipped = 0  # per process: with num_workers > 0, each worker counts its own

    def __len__(self) -> int:
        return len(self.data_uris)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int] | None:
        try:
            lightcurve = read_lightcurve(self.data_uris[index])
            x = torch.as_tensor(self.transform(lightcurve), dtype=torch.float32)
        except (LightCurveUnavailable, ValueError) as error:
            # Unavailable file, or a curve the transform rejects (e.g. negative flux): skip, don't stop.
            self.skipped += 1
            warnings.warn(f"Skipping light curve: {error}", RuntimeWarning, stacklevel=2)
            return None
        return x, self.labels[index]


def map_curves(table: pd.DataFrame, fn: Callable[[LightCurve], dict], workers: int = 8) -> pd.DataFrame:
    """Apply `fn` to every curve in `table` in parallel (downloading and caching as needed).

    Returns one row per curve. Rows for curves that could not be read, or for which `fn`
    raised ValueError, contain only `data_uri` and an `error` message; filter them with
    `result[result.error.isna()]`. Use this for data analysis and classical baselines.
    """
    from torch.utils.data import DataLoader

    dataset = _CurveMap(table["data_uri"].tolist(), fn)
    loader = DataLoader(dataset, batch_size=16, num_workers=workers, collate_fn=list)
    result = pd.DataFrame([item for items in loader for item in items])
    if "error" not in result:
        result["error"] = pd.Series(dtype=object)
    return result


class _CurveMap(Dataset):
    def __init__(self, data_uris: list[str], fn: Callable[[LightCurve], dict]) -> None:
        self.data_uris, self.fn = data_uris, fn

    def __len__(self) -> int:
        return len(self.data_uris)

    def __getitem__(self, index: int) -> dict:
        try:
            return self.fn(read_lightcurve(self.data_uris[index]))
        except (LightCurveUnavailable, ValueError) as error:
            return {"data_uri": self.data_uris[index], "error": f"{type(error).__name__}: {error}"}


def pad_collate(items: list[tuple[torch.Tensor, int] | None]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stack variable-length examples into one batch.

    In:   list of (x, label); x has shape (readings,) or (channels, readings). None items are dropped.
          NaN in x means "no reading here" (a gap).
    Out:  x     (batch, channels, longest)  zero-padded at the end, NaN replaced by 0
          mask  (batch, longest)            True where there is real data, False for padding or gaps
          y     (batch,)                    int64 labels
    """
    items = [item for item in items if item is not None]
    if not items:
        raise RuntimeError("every light curve in this batch was unavailable")
    tensors = [x if x.ndim == 2 else x.unsqueeze(0) for x, _ in items]
    longest = max(t.shape[-1] for t in tensors)
    x = torch.stack([F.pad(t, (0, longest - t.shape[-1])) for t in tensors])
    mask = torch.zeros(len(tensors), longest, dtype=torch.bool)
    for row, t in enumerate(tensors):
        mask[row, :t.shape[-1]] = torch.isfinite(t).all(dim=0)
    x = torch.nan_to_num(x, nan=0.0)
    y = torch.tensor([label for _, label in items], dtype=torch.long)
    return x, mask, y
