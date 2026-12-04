"""Phase-2 predictors: the Tier-2 rows of Planning Tables 2-4 and the causal temporal features of Table G1.

Two groups, so that the first can be used before the Phase-2 download is complete:

**A. From the Phase-1 download** (``FROM_PHASE1_FIELDS``):

| Column      | Units      | Event | Definition                                                                    |
|-------------|------------|-------|-------------------------------------------------------------------------------|
| dUn10_1h    | m/s        | B     | Un10(t) - Un10(t-1h) (Table G1)                                               |
| dT_LS_3h    | K          | B     | 3-h growth of the land-sea contrast dT_LS (Table G1)                          |
| gradn_p     | Pa/km      | B     | MSLP slope along the inland normal n = (0, -1), plane fit within 75 km (E.1) |
| conv10      | 1e-5 s-1   | B     | 10-m convergence -(du/dx + dv/dy), affine wind fit within 37.5 km (E.3)       |
| RH2m_max3h  | %          | F     | max of RH2m over t-2h..t (Table G1)                                           |
| DTd         | K          | F     | dewpoint depression T2m - Td (Bolton, D.2), station land cell                 |
| DTd_min3h   | K          | F     | min of DTd over t-2h..t (Table G1)                                            |
| V10_mean3h  | m/s        | F     | mean of V10 over t-2h..t (Table G1)                                           |
| dV100_10    | m/s        | F     | V100 - V10 (shear / stability proxy, Table 3)                                 |
| dp_6h       | Pa         | H     | p_msl(t) - p_msl(t-6h) (Table G1)                                             |
| G10_max3h   | m/s        | H     | max of the hourly gusts over t-2h..t, i.e. over (t-3h, t] (Table 4)           |
| V925_mean3h | m/s        | H     | mean of V925 over t-2h..t (Table G1)                                          |
| dV925_10    | m/s        | H     | V925 - V10, downward-momentum potential (Table 4)                             |
| gradp_syn   | Pa/km      | H     | MSLP gradient magnitude, plane fit within 150 km (E.1; clipped by the crop)  |
| Vg          | m/s        | H     | geostrophic wind speed from the same fit, rho = p_msl / (R_d T2m) (E.2)       |

**B. From the Phase-2 download** (``FROM_PHASE2_FIELDS``; ``download.py --phase 2``):

| Column      | Units      | Event | Definition                                                                    |
|-------------|------------|-------|-------------------------------------------------------------------------------|
| H_SW        | MJ/m2      | B     | net solar energy since sunrise, mean of the 3 land cells at x_L (C.3)         |
| LTS850      | K          | B     | theta_850 (bilinear) - theta_2m (D.4)                                         |
| dT_sk       | K          | B     | skin temperature land point - sea point (pure cells, F.1)                     |
| C_LW3h      | MJ/m2      | F     | net long-wave loss over the last 3 h, station land cell (C.4)                 |
| R6h         | mm         | F     | precipitation over the last 6 h, station land cell (C.4)                      |
| q925        | g/kg       | F     | specific humidity at 925 hPa from T925, RH925 (D.3)                          |
| T2mL_TskS   | K          | F     | 2-m temperature at x_L - skin temperature at x_S (Table 3)                    |
| zeta850     | 1e-5 s-1   | H     | 850-hPa relative vorticity dv/dx - du/dy, affine fit within 75 km (E.4)       |

Every temporal feature uses only t and earlier hours, and is NaN if one of those hours is missing.
Spatial fits use earth-relative winds and a local east/north metric around the station; a missing value in
any cell of the fit gives NaN for that hour.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from src.common.cerra.collocation import collocate, earth_relative_wind, local_xy_km
from src.common.cerra.config import LAND_POINT, STATION
from src.phase1.predictors import change, wind_components
from src.phase2 import physics as ph

RADII_KM = {"local_gradient": 75.0, "synoptic": 150.0, "convergence": 37.5, "vorticity": 75.0}
INLAND_NORMAL = (0.0, -1.0)  # same west-east coastline as in Phase 1

FROM_PHASE1_FIELDS = ["dUn10_1h", "dT_LS_3h", "gradn_p", "conv10", "RH2m_max3h", "DTd", "DTd_min3h", "V10_mean3h",
                      "dV100_10", "dp_6h", "G10_max3h", "V925_mean3h", "dV925_10", "gradp_syn", "Vg"]
FROM_PHASE2_FIELDS = ["H_SW", "LTS850", "dT_sk", "C_LW3h", "R6h", "q925", "T2mL_TskS", "zeta850"]


def plane_slopes(field: xr.DataArray, invariant: xr.Dataset, radius_km: float, station=STATION):
    """(d/dx, d/dy) per metre of a field for every hour, from a plane fit within ``radius_km`` of the station.

    Returns two Series indexed by valid_time and the number of grid cells used.
    """
    x, y = local_xy_km(invariant["latitude"].values, invariant["longitude"].values, *station)
    cells, operator = ph.plane_fit_operator(x, y, radius_km)
    values = field.transpose("valid_time", "y", "x").values
    ddx, ddy = ph.apply_plane_fit(values, cells, operator)
    times = field.indexes["valid_time"]
    return pd.Series(ddx, index=times), pd.Series(ddy, index=times), len(cells)


def from_phase1_fields(base: pd.DataFrame, data: dict, station=STATION, verbose: bool = True) -> pd.DataFrame:
    """Group A. ``base`` is ``phase1.predictors.build_predictors`` output, ``data`` from ``loading.load_all``
    (use ``half_window=None`` so that the spatial fits see the whole cropped area)."""
    sl, invariant = data["sl"], data["invariant"]
    f = pd.DataFrame(index=base.index)
    # breeze: transitions
    f["dUn10_1h"] = change(base["Un10"], 1)
    f["dT_LS_3h"] = change(base["dT_LS"], 3)
    # fog: saturation history and mixing
    f["RH2m_max3h"] = ph.trailing_stat(base["RH2m"], 3, "max")
    f["DTd"] = base["T2m"] - ph.dewpoint(base["T2m"], base["RH2m"])
    f["DTd_min3h"] = ph.trailing_stat(f["DTd"], 3, "min")
    f["V10_mean3h"] = ph.trailing_stat(base["V10"], 3, "mean")
    f["dV100_10"] = base["V100"] - base["V10"]
    # HWE: persistence and vertical momentum
    f["dp_6h"] = change(base["p_msl"], 6)
    f["G10_max3h"] = ph.trailing_stat(base["G10"], 3, "max")
    f["V925_mean3h"] = ph.trailing_stat(base["V925"], 3, "mean")
    f["dV925_10"] = base["V925"] - base["V10"]

    # pressure forcing (E.1, E.2): MSLP is smooth over land and sea, so all cells are used
    dpdx, dpdy, n_local = plane_slopes(sl["msl"], invariant, RADII_KM["local_gradient"], station)
    f["gradn_p"] = (INLAND_NORMAL[0] * dpdx + INLAND_NORMAL[1] * dpdy).reindex(f.index) * 1000.0
    dpdx, dpdy, n_syn = plane_slopes(sl["msl"], invariant, RADII_KM["synoptic"], station)
    f["gradp_syn"] = np.hypot(dpdx, dpdy).reindex(f.index) * 1000.0
    ug, vg = ph.geostrophic_wind(dpdx.reindex(f.index), dpdy.reindex(f.index), base["p_msl"], base["T2m"], station[0])
    f["Vg"] = np.hypot(ug, vg)

    # 10-m convergence (E.3): CERRA 10-m direction is true-north, so (u, v) are east/north per cell
    u10, v10 = wind_components(sl["si10"], sl["wdir10"])
    dudx, _, n_conv = plane_slopes(u10, invariant, RADII_KM["convergence"], station)
    _, dvdy, _ = plane_slopes(v10, invariant, RADII_KM["convergence"], station)
    f["conv10"] = -(dudx + dvdy).reindex(f.index) * 1e5
    if verbose:
        print(f"Plane fits: local MSLP gradient {n_local} cells, synoptic {n_syn} cells, convergence {n_conv} cells")
    return f[FROM_PHASE1_FIELDS]


def hourly_skin_temperature(phase2: dict) -> xr.DataArray:
    """Skin temperature at every hour: analysis at 00, 03, ... UTC, forecast leads +1/+2 h in between."""
    accum = phase2["accum"]
    forecast = accum["skt"].isel(valid_time=np.flatnonzero(np.isin(accum["lead_hour"].values, [1, 2])))
    skin = xr.concat([phase2["skt"]["skt"], forecast], dim="valid_time", coords="minimal", compat="override")
    skin = skin.sortby("valid_time")
    if skin.indexes["valid_time"].has_duplicates:
        raise ValueError("Skin temperature: analysis and forecast leads overlap")
    return skin


def from_phase2_fields(base: pd.DataFrame, data: dict, phase2: dict, selections: dict, station=STATION,
                       verbose: bool = True) -> pd.DataFrame:
    """Group B. ``phase2`` from ``loading.load_phase2`` on the same grid as ``data``."""
    invariant, accum = data["invariant"], phase2["accum"]
    f = pd.DataFrame(index=base.index)
    lead = pd.Series(accum["lead_hour"].values, index=accum.indexes["valid_time"])

    def hourly_amount(name: str, selection: dict) -> pd.Series:
        """Collocate first (a weighted mean is linear), then de-accumulate the forecast leads (C.2)."""
        return ph.deaccumulate(collocate(accum[name], selection), lead)

    # breeze: heating of the land since sunrise (C.3), mean of the 3 land cells around x_L
    solar = hourly_amount("ssr", selections["land_point_mean3"])
    f["H_SW"] = ph.heating_since_sunrise(solar, LAND_POINT).reindex(f.index) / 1e6
    # fog: long-wave loss of the last 3 h and precipitation of the last 6 h at the station (C.4)
    thermal = hourly_amount("str", selections["station_land"])
    f["C_LW3h"] = -ph.trailing_sum(thermal, 3).reindex(f.index) / 1e6
    rain = hourly_amount("tp", selections["station_land"])
    f["R6h"] = ph.trailing_sum(rain, 6).reindex(f.index)
    if verbose:
        # GRIB packing gives increments of about -5e-4 mm; a time-handling error gives whole millimetres
        negative = int((rain < -0.01).sum())
        print(f"Precipitation increments < -0.01 mm (time-handling check, Appendix C.2): {negative} "
              f"(smallest {rain.min():.1e} mm)")
        print(f"Net solar energy < 0 at x_L: {int((solar < -1e-3).sum())} hours")

    # skin temperature contrasts (F.1, Table 3): pure land / sea cells only
    skin = hourly_skin_temperature(phase2)
    tsk_land = collocate(skin, selections["land_point"]).reindex(f.index)
    tsk_sea = collocate(skin, selections["sea_point"]).reindex(f.index)
    f["dT_sk"] = tsk_land - tsk_sea
    f["T2mL_TskS"] = base["T2m_L"] - tsk_sea

    # stability and moisture aloft (D.3, D.4): smooth fields -> bilinear at the station
    bilinear = selections["station_bilinear"]
    t850 = collocate(phase2["pl850"]["t"], bilinear).reindex(f.index)
    theta_2m = ph.potential_temperature(base["T2m"], base["p_s"])
    f["LTS850"] = ph.potential_temperature(t850, 85000.0) - theta_2m
    t925 = collocate(phase2["pl925"]["t"], bilinear).reindex(f.index)
    rh925 = collocate(phase2["pl925"]["r"], bilinear).reindex(f.index)
    f["q925"] = ph.specific_humidity(t925, rh925, 92500.0) * 1000.0

    # 850-hPa relative vorticity (E.4), affine fit of earth-relative winds
    lat, lon = invariant["latitude"].values, invariant["longitude"].values
    u850, v850 = earth_relative_wind(phase2["pl850"]["u"], phase2["pl850"]["v"], lat, lon)
    _, dudy, n_vort = plane_slopes(u850, invariant, RADII_KM["vorticity"], station)
    dvdx, _, _ = plane_slopes(v850, invariant, RADII_KM["vorticity"], station)
    f["zeta850"] = (dvdx - dudy).reindex(f.index) * 1e5
    if verbose:
        print(f"Plane fit: 850-hPa vorticity {n_vort} cells")
    return f[FROM_PHASE2_FIELDS]
