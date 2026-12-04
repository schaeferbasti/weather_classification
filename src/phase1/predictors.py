"""Phase-1 rapid CERRA predictors (Planning.md Section 1.2, Table P1).

| #  | Column     | Units  | Event        | Source / collocation                                      |
|----|------------|--------|--------------|-----------------------------------------------------------|
| 1  | V10        | m/s    | B, F, H      | direct, nearest pure land cell to the station             |
| 2  | RH2m       | %      | B, F         | direct, nearest land cell                                 |
| 3  | C_L        | 0-1    | B, F         | direct (CERRA %), nearest land cell                       |
| 4  | G10        | m/s    | H            | forecast-only max gust of the past hour, nearest land cell |
| 5  | Un10       | m/s    | B, F         | -v10 from speed/direction (positive onshore)              |
| 6  | dUn10_3h   | m/s    | B            | Un10(t) - Un10(t-3h)                                      |
| 7  | dT2m_3h    | K      | F            | T2m(t) - T2m(t-3h), nearest land cell                     |
| 8  | dT_LS      | K      | B            | T2m(nearest land cell at x_L) - T2m(nearest sea cell at x_S) |
| 9  | dp_3h      | Pa     | H            | MSLP bilinear, 3-h difference                             |
| 10 | V100       | m/s    | H            | (u, v) per cell -> bilinear -> speed                      |
| 11 | V925       | m/s    | H            | grid-relative u/v rotated to east/north -> bilinear       |
| 12 | Un925      | m/s    | B            | -v925 (positive onshore)                                  |
| 13 | LTS925     | K      | F            | theta_925 (bilinear) - theta_2m (land cell T2m, p_s)      |
| 14 | S_sun      | 0-1    | B, F         | max(0, sin(solar elevation)) at the station (pvlib)       |

Only past values enter the 3-h differences, so nothing leaks from the future. If the hour t-3h is
missing, the difference is NaN rather than a difference to the wrong time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common.cerra.collocation import collocate, earth_relative_wind
from src.common.cerra.config import KAPPA, STATION

RAPID_SETS = {
    "breeze": ["dT_LS", "Un10", "V10", "dUn10_3h", "Un925", "RH2m", "C_L", "S_sun"],
    "fog": ["RH2m", "V10", "C_L", "dT2m_3h", "LTS925", "Un10", "S_sun"],
    "hwe": ["V10", "G10", "V100", "V925", "dp_3h"],
}
# Comparison (a) of Planning.md Section 1.3 step 7, "downloaded direct CERRA fields only": the same
# collocated fields, but no contrasts, tendencies, projections or stability indices.
# This is a PROPOSAL - to be checked with Arnaud.
DIRECT_SETS = {
    "breeze": ["T2m_L", "T2m_S", "V10", "u10", "Un10", "RH2m", "C_L", "u925", "Un925"],
    "fog": ["RH2m", "V10", "C_L", "T2m", "T925", "p_s"],
    "hwe": ["V10", "G10", "V100", "u925", "Un925", "p_msl"],
}
FEATURE_COLUMNS = list(dict.fromkeys(
    [*(c for s in RAPID_SETS.values() for c in s), *(c for s in DIRECT_SETS.values() for c in s), "dT_LS_mean3"]
))
QC_COLUMNS = ["lead_hour", "source_type", "gust_lead_hour"]


def change(series: pd.Series, hours: int) -> pd.Series:
    """X(t) - X(t - hours), matched by timestamp."""
    return series - series.shift(freq=pd.Timedelta(hours=hours)).reindex(series.index)


def solar_proxy(times: pd.DatetimeIndex, point=STATION) -> np.ndarray:
    """S_sun = max(0, sin(apparent solar elevation)) with the NREL SPA (pvlib), times in UTC."""
    from pvlib import solarposition

    sun = solarposition.get_solarposition(times.tz_localize("UTC"), latitude=point[0], longitude=point[1],
                                          method="nrel_numpy")
    return np.maximum(0.0, np.sin(np.deg2rad(sun["apparent_elevation"].to_numpy())))


def wind_components(speed, direction_deg):
    """Meteorological direction (from, clockwise from north) -> eastward u, northward v (Appendix D.1)."""
    direction = np.deg2rad(direction_deg)
    return -speed * np.sin(direction), -speed * np.cos(direction)


def build_predictors(data: dict, selections: dict, station=STATION) -> pd.DataFrame:
    """All rapid predictors plus intermediate direct columns and QC metadata, indexed by hourly valid_time.

    ``data`` is the output of ``loading.load_all`` and ``selections`` of ``collocation.select_cells``.
    """
    sl, gust, pl, hl, invariant = data["sl"], data["gust"], data["pl925"], data["hl100"], data["invariant"]
    land, bilinear = selections["station_land"], selections["station_bilinear"]

    f = pd.DataFrame(index=sl.indexes["valid_time"].rename("valid_time"))
    f["lead_hour"] = sl["lead_hour"].values
    f["source_type"] = np.where(f["lead_hour"] == 0, "analysis", "forecast")

    # 1-3: direct surface fields, nearest pure land cell
    f["V10"] = collocate(sl["si10"], land)
    f["RH2m"] = collocate(sl["r2"], land)
    if float(sl["lcc"].max()) > 100.0 + 1e-3:
        raise ValueError("low_cloud_cover is expected in percent")
    f["C_L"] = collocate(sl["lcc"], land) / 100.0  # harmonise to 0-1 (Table 1)

    # 4: gust valid at t = max over (t-1h, t]; at analysis hours it comes from lead +3 h of the previous cycle
    f["G10"] = collocate(gust["fg10"], land).reindex(f.index)
    f["gust_lead_hour"] = pd.Series(gust["lead_hour"].values, index=gust.indexes["valid_time"]).reindex(f.index)

    # 5-6: coast-normal 10-m wind. Direction from a single cell, so converting to components is safe.
    u10, v10 = wind_components(f["V10"], collocate(sl["wdir10"], land))
    f["u10"] = u10  # coast-parallel component
    f["Un10"] = -v10  # inland normal n = (0, -1): positive = onshore
    f["dUn10_3h"] = change(f["Un10"], 3)

    # 7: 3-h 2-m temperature change (rapid stand-in for nocturnal cooling)
    f["T2m"] = collocate(sl["t2m"], land)
    f["dT2m_3h"] = change(f["T2m"], 3)

    # 8: land-sea 2-m temperature contrast, same variable on both sides
    f["T2m_L"] = collocate(sl["t2m"], selections["land_point"])
    f["T2m_S"] = collocate(sl["t2m"], selections["sea_point"])
    f["dT_LS"] = f["T2m_L"] - f["T2m_S"]
    f["dT_LS_mean3"] = (collocate(sl["t2m"], selections["land_point_mean3"])
                        - collocate(sl["t2m"], selections["sea_point_mean3"]))

    # 9: MSLP is smooth across the coast -> bilinear
    f["p_msl"] = collocate(sl["msl"], bilinear)
    f["dp_3h"] = change(f["p_msl"], 3)

    # 10: 100-m wind: components per cell, then bilinear, then speed (never interpolate angles)
    u_hl, v_hl = wind_components(hl["ws"], hl["wdir"])
    f["V100"] = np.hypot(collocate(u_hl, bilinear), collocate(v_hl, bilinear)).reindex(f.index)

    # 11-12: 925-hPa wind; rotate grid-relative components to east/north if the GRIB flag says so
    lat, lon = invariant["latitude"].values, invariant["longitude"].values
    u925, v925 = earth_relative_wind(pl["u"], pl["v"], lat, lon)
    f["u925"] = collocate(u925, bilinear).reindex(f.index)
    v925_station = collocate(v925, bilinear).reindex(f.index)
    f["V925"] = np.hypot(f["u925"], v925_station)
    f["Un925"] = -v925_station

    # 13: lower-tropospheric stability, theta_925 - theta_2m (T2m and p_s from the same land cell)
    f["T925"] = collocate(pl["t"], bilinear).reindex(f.index)
    f["p_s"] = collocate(sl["sp"], land)
    theta_925 = f["T925"] * (1000.0 / 925.0) ** KAPPA
    theta_2m = f["T2m"] * (100000.0 / f["p_s"]) ** KAPPA
    f["LTS925"] = theta_925 - theta_2m

    # 14: astronomical heating proxy
    f["S_sun"] = solar_proxy(f.index, station)
    return f
