"""Restartable download of the Phase-1 ("Rapid") CERRA fields from the Copernicus Climate Data Store.

Needs a CDS account, the CERRA licence accepted once, and ``~/.cdsapirc``
(https://cds.climate.copernicus.eu/how-to-api). Run from the repository root:

    python -m src.common.cerra.download                  # full period
    python -m src.common.cerra.download --start 2013-10-01 --end 2013-10-02   # quick test
    python -m src.common.cerra.download --phase 2        # Phase-2 fields -> <Data>/cerra_phase2

Hourly series are assembled later (Planning.md Appendix C.1):

    valid time            00   01      02      03   04      ...
    instantaneous fields  an   00+1h   00+2h   an   03+1h   ...
    gust (max past hour)  21+3h 00+1h  00+2h   00+3h 03+1h  ...

so every stream is requested as analysis (lead 0) and/or forecast leads, one request per month.

CERRA on the CDS has no sub-area option: every file covers all of Europe (~3 GB per monthly request).
Each file is therefore cropped to ``CROP_BOX`` right after download and, unless ``--keep-raw``,
the raw file is deleted. Finished files are skipped, so the script can simply be rerun.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from src.common.cerra.config import (
    CROP_BOX,
    DEFAULT_LOCAL_DIR,
    DEFAULT_PHASE2_DIR,
    DEFAULT_RAW_DIR,
    DOWNLOAD_END,
    DOWNLOAD_START,
)

CYCLES = ["00:00", "03:00", "06:00", "09:00", "12:00", "15:00", "18:00", "21:00"]

# file prefix: (CDS dataset, variables/levels, lead hours with 0 = analysis)
REQUESTS = {
    "sl": (
        "reanalysis-cerra-single-levels",
        {
            "variable": [
                "2m_temperature",
                "2m_relative_humidity",
                "10m_wind_speed",
                "10m_wind_direction",
                "surface_pressure",
                "mean_sea_level_pressure",
                "low_cloud_cover",
            ],
            "level_type": "surface_or_atmosphere",
        },
        [0, 1, 2],
    ),
    "gust": (
        "reanalysis-cerra-single-levels",
        {"variable": ["10m_wind_gust_since_previous_post_processing"], "level_type": "surface_or_atmosphere"},
        [1, 2, 3],
    ),
    "pl925": (
        "reanalysis-cerra-pressure-levels",
        {"variable": ["temperature", "u_component_of_wind", "v_component_of_wind"], "pressure_level": ["925"]},
        [0, 1, 2],
    ),
    "hl100": (
        "reanalysis-cerra-height-levels",
        {"variable": ["wind_speed", "wind_direction"], "height_level": ["100_m"]},
        [0, 1, 2],
    ),
}

# Phase 2 (Planning Sections 6.1-6.3, Tier 2 for breeze, fog and HWE; Appendix C for the accumulations).
# Fields that are already in REQUESTS or can be computed from them are not repeated (MSLP gradient,
# geostrophic wind, convergence, 3-h gust maximum, V925-V10, LTS925, dewpoint, V100-V10).
PHASE2_REQUESTS = {
    # skin temperature: land-sea skin contrast (breeze), air-sea difference (fog); instantaneous like T2m
    "skt": (
        "reanalysis-cerra-single-levels",
        {"variable": ["skin_temperature"], "level_type": "surface_or_atmosphere"},
        [0],
    ),
    # forecast leads +1..+3 h: accumulated net solar (H_SW), net thermal (C_LW,3h), precipitation (R_6h);
    # skin temperature at +1/+2 h completes the hourly series (+3 h is not used)
    "accum": (
        "reanalysis-cerra-single-levels",
        {
            "variable": [
                "surface_net_solar_radiation",
                "surface_net_thermal_radiation",
                "total_precipitation",
                "skin_temperature",
            ],
            "level_type": "surface_or_atmosphere",
        },
        [1, 2, 3],
    ),
    # 850 hPa T (LTS850), u/v (850-hPa vorticity) and RH at 925 hPa (q925); 925 T/u/v are repeated
    "pl2": (
        "reanalysis-cerra-pressure-levels",
        {
            "variable": ["temperature", "u_component_of_wind", "v_component_of_wind", "relative_humidity"],
            "pressure_level": ["850", "925"],
        },
        [0, 1, 2],
    ),
}
PHASES = {1: (REQUESTS, DEFAULT_LOCAL_DIR, True), 2: (PHASE2_REQUESTS, DEFAULT_PHASE2_DIR, False)}

INVARIANT_REQUEST = {
    "variable": ["land_sea_mask", "orography"],
    "level_type": "surface_or_atmosphere",
    "data_type": ["reanalysis"],
    "product_type": "analysis",
    "year": ["2013"],
    "month": ["07"],
    "day": ["01"],
    "time": ["00:00"],
    "data_format": "netcdf",
}


def lead_tag(lead: int) -> str:
    """File tag of a lead: 0 -> 'an' (analysis), 1 -> 'fc1', ..."""
    return "an" if lead == 0 else f"fc{lead}"


def crop_to_box(ds: xr.Dataset, box: dict = CROP_BOX) -> xr.Dataset:
    """Keep only the grid rows/columns that contain points of the lat/lon box."""
    lat = ds["latitude"].values
    lon = (ds["longitude"].values + 180.0) % 360.0 - 180.0  # CERRA stores 0..360
    inside = (lat >= box["lat"][0]) & (lat <= box["lat"][1]) & (lon >= box["lon"][0]) & (lon <= box["lon"][1])
    if not inside.any():
        raise ValueError(f"No grid cell inside {box}")
    rows = np.flatnonzero(inside.any(axis=1))
    cols = np.flatnonzero(inside.any(axis=0))
    cropped = ds.isel(y=slice(rows[0], rows[-1] + 1), x=slice(cols[0], cols[-1] + 1))
    # Remember where the crop starts, so local cell (j, i) = full-grid cell (crop_y0 + j, crop_x0 + i)
    return cropped.assign_attrs(crop_y0=int(rows[0]), crop_x0=int(cols[0]))


def retrieve_and_crop(client, dataset: str, request: dict, target: Path, raw_dir: Path, keep_raw: bool = False):
    """Download one request (unless ``target`` exists), crop it, and optionally delete the raw file."""
    if target.exists():
        return
    raw = raw_dir / target.name.replace(".nc", "_raw.nc")
    if not raw.exists():
        print(f"Requesting {target.name} ...", flush=True)
        partial = raw.with_suffix(".nc.part")
        client.retrieve(dataset, request, str(partial))
        partial.rename(raw)
    with xr.open_dataset(raw) as ds:
        cropped = crop_to_box(ds).load()
    tmp = target.with_suffix(".nc.part")  # never leave a half-written file that would be skipped next time
    cropped.to_netcdf(tmp)
    tmp.rename(target)
    if not keep_raw:
        raw.unlink()


def monthly_requests(start: str, end: str, requests: dict = REQUESTS):
    """Yield ``(dataset, request, file_name)`` for every month, stream and lead."""
    days = pd.date_range(start, end, freq="D")
    for month, month_days in days.groupby(days.to_period("M")).items():
        for prefix, (dataset, variables, leads) in requests.items():
            for lead in leads:
                request = {
                    **variables,
                    "data_type": ["reanalysis"],
                    "product_type": "analysis" if lead == 0 else "forecast",
                    "year": [str(month.year)],
                    "month": [f"{month.month:02d}"],
                    "day": [f"{day.day:02d}" for day in month_days],
                    "time": CYCLES,
                    "data_format": "netcdf",
                }
                if lead > 0:
                    request["leadtime_hour"] = [str(lead)]
                yield dataset, request, f"{prefix}_{lead_tag(lead)}_{month.strftime('%Y%m')}.nc"


def download(
        local_dir: Path | None = None,
        raw_dir: Path = DEFAULT_RAW_DIR,
        start: str = DOWNLOAD_START,
        end: str = DOWNLOAD_END,
        keep_raw: bool = False,
        dry_run: bool = False,
        phase: int = 1,
):
    requests, default_dir, with_invariant = PHASES[phase]
    local_dir = local_dir or default_dir
    jobs = [("reanalysis-cerra-single-levels", INVARIANT_REQUEST, "invariant.nc")] if with_invariant else []
    jobs += list(monthly_requests(start, end, requests))
    todo = [job for job in jobs if not (local_dir / job[2]).exists()]
    print(f"{len(jobs)} files for {start} .. {end}: {len(jobs) - len(todo)} done, {len(todo)} to download "
          f"-> {local_dir}")
    if dry_run:
        for dataset, request, name in todo:
            print(f"  {name}: {dataset}, {request['product_type']}, {request['variable']}"
                  + (f", {request['pressure_level']} hPa" if "pressure_level" in request else ""))
        return

    import cdsapi  # only needed when actually downloading

    raw_dir.mkdir(parents=True, exist_ok=True)
    local_dir.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()
    for dataset, request, name in todo:
        retrieve_and_crop(client, dataset, request, local_dir / name, raw_dir, keep_raw)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", type=int, choices=sorted(PHASES), default=1,
                   help="1 = rapid fields (default), 2 = Phase-2 fields (skin temperature, accumulations, 850 hPa)")
    p.add_argument("--local-dir", type=Path, default=None,
                   help="cropped output files (default <Data>/cerra_rapid, or <Data>/cerra_phase2 with --phase 2)")
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="temporary full-Europe files")
    p.add_argument("--start", default=DOWNLOAD_START)
    p.add_argument("--end", default=DOWNLOAD_END)
    p.add_argument("--keep-raw", action="store_true", help="keep the full-Europe files (several GB each)")
    p.add_argument("--dry-run", action="store_true", help="only list the files that would be requested")
    a = p.parse_args()
    download(a.local_dir and a.local_dir.expanduser(), a.raw_dir.expanduser(), a.start, a.end, a.keep_raw,
             a.dry_run, a.phase)


if __name__ == "__main__":
    main()
