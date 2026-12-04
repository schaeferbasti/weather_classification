"""Open the cropped CERRA files and stack analyses and forecast leads into hourly series."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from src.common.cerra.collocation import local_xy_km
from src.common.cerra.config import HALF_WINDOW, STATION
from src.common.cerra.download import lead_tag

# Short name used in this package -> names that CDS/cfgrib may give the variable inside the NetCDF file
VARIABLE_NAMES = {
    "t2m": ["t2m", "2t"],
    "r2": ["r2", "2r"],
    "si10": ["si10", "10si"],
    "wdir10": ["wdir10", "10wdir"],
    "sp": ["sp"],
    "msl": ["msl", "prmsl"],
    "lcc": ["lcc"],
    "fg10": ["fg10", "10fg", "i10fg"],
    "t": ["t"],
    "u": ["u"],
    "v": ["v"],
    "ws": ["ws", "si", "si100", "wind_speed"],
    "wdir": ["wdir", "wd", "dir"],
    "lsm": ["lsm"],
    "skt": ["skt"],
    "ssr": ["ssr", "nsss"],
    "str": ["str", "nlwrs"],
    "tp": ["tp"],
    "r": ["r"],
    "orog": ["orog"],
}

# file prefix -> (leads, variables) as used by the predictors
STREAMS = {
    "sl": ([0, 1, 2], ["t2m", "r2", "si10", "wdir10", "sp", "msl", "lcc"]),
    "gust": ([1, 2, 3], ["fg10"]),
    "pl925": ([0, 1, 2], ["t", "u", "v"]),
    "hl100": ([0, 1, 2], ["ws", "wdir"]),
}
# Phase-2 streams (download.py --phase 2). pl2 holds 850 and 925 hPa, loaded one level at a time.
PHASE2_STREAMS = {
    "skt": ([0], ["skt"]),
    "accum": ([1, 2, 3], ["ssr", "str", "tp", "skt"]),
    "pl2": ([0, 1, 2], ["t", "u", "v", "r"]),
}


def select_level(ds: xr.Dataset, level: float, path: Path) -> xr.Dataset:
    """Keep one pressure level of a file with several levels (the dimension name differs between tools)."""
    for dim in ds.dims:
        if dim in ("valid_time", "y", "x") or dim not in ds.coords:
            continue
        values = np.asarray(ds[dim].values, dtype=float)
        for scale in (1.0, 100.0):  # hPa or Pa
            hit = np.flatnonzero(np.isclose(values, level * scale))
            if len(hit) == 1:
                return ds.isel({dim: int(hit[0])}, drop=True)
    raise ValueError(f"{path.name}: level {level} hPa not found in {dict(ds.sizes)}")


def open_local(path: Path, variables: list[str], window: dict | None = None, level: float | None = None) -> xr.Dataset:
    """Open one cropped file, give the variables fixed short names and drop the size-1 level dimension.

    ``level`` (hPa) selects one pressure level from a file that contains several.
    """
    ds = xr.open_dataset(path)
    rename = {}
    for short in variables:
        found = [
            name
            for name in ds.data_vars
            if name in VARIABLE_NAMES[short] or ds[name].attrs.get("GRIB_shortName") in VARIABLE_NAMES[short]
        ]
        if not found:
            available = {name: ds[name].attrs.get("long_name") for name in ds.data_vars}
            raise KeyError(f"{path.name}: no variable for '{short}'. Available: {available}")
        rename[found[0]] = short
    ds = ds[list(rename)].rename(rename)
    if level is not None:
        ds = select_level(ds, level, path)
    level_dims = [dim for dim in ds.dims if dim not in ("valid_time", "y", "x")]
    if any(ds.sizes[dim] != 1 for dim in level_dims):
        raise ValueError(f"{path.name}: expected one level, got {dict(ds.sizes)}")
    ds = ds.isel({dim: 0 for dim in level_dims}, drop=True)
    ds = ds.drop_vars([name for name in ds.coords if name not in ("valid_time", "latitude", "longitude")])
    return ds.isel(window) if window else ds


def load_invariant(local_dir: Path, station: tuple[float, float] = STATION, half_window: int | None = HALF_WINDOW):
    """Land-sea mask and orography in a (2*half_window+1)^2 window around the station.

    Returns ``(invariant, window, grid_offset)``; ``window`` is reused for every other field and
    ``grid_offset`` is the full-CERRA-grid index of window cell (0, 0), for the QC table.
    ``half_window=None`` keeps the whole cropped area (needed for the Phase-2 spatial fits).
    """
    full = open_local(local_dir / "invariant.nc", ["lsm", "orog"])
    if "valid_time" in full.dims:
        full = full.isel(valid_time=0, drop=True)
    if half_window is None:
        return full.load(), None, (full.attrs.get("crop_y0", 0), full.attrs.get("crop_x0", 0))
    x, y = local_xy_km(full["latitude"].values, full["longitude"].values, *station)
    j_st, i_st = np.unravel_index(np.argmin(np.hypot(x, y)), x.shape)
    if not (half_window <= j_st < x.shape[0] - half_window and half_window <= i_st < x.shape[1] - half_window):
        raise ValueError("The window around the station does not fit into the cropped files; enlarge CROP_BOX.")
    window = {"y": slice(j_st - half_window, j_st + half_window + 1),
              "x": slice(i_st - half_window, i_st + half_window + 1)}
    grid_offset = (full.attrs.get("crop_y0", 0) + window["y"].start, full.attrs.get("crop_x0", 0) + window["x"].start)
    return full.isel(window).load(), window, grid_offset


def load_hourly(local_dir: Path, prefix: str, window: dict | None = None, verbose: bool = True,
                streams: dict = STREAMS, level: float | None = None) -> xr.Dataset:
    """Stack analysis (lead 0) and forecast-lead files of one stream into one series along valid_time.

    The lead used at each valid time is kept in the ``lead_hour`` coordinate (0 = analysis).
    """
    leads, variables = streams[prefix]
    parts = []
    for lead in leads:
        files = sorted(local_dir.glob(f"{prefix}_{lead_tag(lead)}_*.nc"))
        if not files:
            raise FileNotFoundError(f"No {prefix}_{lead_tag(lead)}_*.nc in {local_dir}. Run the download first.")
        part = xr.concat(
            [open_local(f, variables, window, level) for f in files], dim="valid_time", coords="minimal", compat="override"
        )
        parts.append(part.assign_coords(lead_hour=("valid_time", np.full(part.sizes["valid_time"], lead))))
    ds = xr.concat(parts, dim="valid_time", coords="minimal", compat="override").sortby("valid_time")

    times = ds.indexes["valid_time"]
    if times.has_duplicates:
        raise ValueError(f"{prefix}: duplicated valid times {times[times.duplicated()][:3].tolist()}")
    if verbose:
        missing = pd.date_range(times[0], times[-1], freq="h").difference(times)
        leads_count = dict(zip(*(v.tolist() for v in np.unique(ds["lead_hour"], return_counts=True))))
        name = prefix if level is None else f"{prefix}@{level:g}"
        print(f"{name:9s}: {times[0]} .. {times[-1]}, {len(times)} hours, missing {len(missing)}, leads {leads_count}")
    return ds.load()


def _same_grid(ds: xr.Dataset, invariant: xr.Dataset, name: str) -> xr.Dataset:
    if not (np.allclose(ds["latitude"], invariant["latitude"]) and np.allclose(ds["longitude"], invariant["longitude"])):
        raise ValueError(f"{name} is on a different grid window than the invariant fields")
    return ds


def load_all(local_dir: Path, station: tuple[float, float] = STATION, half_window: int | None = HALF_WINDOW) -> dict:
    """Invariant fields plus the four hourly streams, all on the same window around the station."""
    invariant, window, grid_offset = load_invariant(local_dir, station, half_window)
    data = {"invariant": invariant, "grid_offset": grid_offset, "window": window}
    for prefix in STREAMS:
        data[prefix] = _same_grid(load_hourly(local_dir, prefix, window), invariant, prefix)
    return data


def load_phase2(local_dir: Path, invariant: xr.Dataset, window: dict | None = None) -> dict:
    """The Phase-2 streams on the grid of ``invariant`` (from ``load_all``): skt, accum, pl850, pl925."""
    data = {prefix: _same_grid(load_hourly(local_dir, prefix, window, streams=PHASE2_STREAMS), invariant, prefix)
            for prefix in ("skt", "accum")}
    for level in (850, 925):
        data[f"pl{level}"] = _same_grid(
            load_hourly(local_dir, "pl2", window, streams=PHASE2_STREAMS, level=level), invariant, f"pl2@{level}")
    return data
