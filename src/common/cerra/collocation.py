"""From CERRA grid cells to points (Planning.md Section 4 and Appendix B).

CERRA stores values on a 5.5-km Lambert grid with 2-D ``latitude[y, x]`` / ``longitude[y, x]``
(rotated by ~4.3° against east at Dunkerque). Every method here turns a point into
**cells + weights**: nearest cell = 1 cell with weight 1, mean of 3 cells = 3 x 1/3,
bilinear = 4 cells with weights that add up to 1. ``collocate`` then applies them to a field.

Rules: surface fields never mix land and sea cells (nearest pure cell, m >= 0.8 or m <= 0.2);
smooth fields (MSLP, 925 hPa, 100 m) are interpolated bilinearly; winds are handled as (u, v),
never as interpolated direction angles. ``notebooks/cerra_interpolation_tutorial.ipynb`` walks
through these steps on a toy grid and on a real file.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from src.common.cerra.config import (
    EARTH_RADIUS_KM,
    LAND_MIN,
    LAND_POINT,
    SAME_SURFACE_RADIUS_KM,
    SEA_MAX,
    SEA_POINT,
    STATION,
)


def local_xy_km(lat, lon, lat0, lon0):
    """Kilometres east (x) and north (y) of the reference point (lat0, lon0).

    Flat approximation, accurate to better than 0.1 % within 30 km. Handles CERRA's 0..360 longitudes.
    """
    dlon = (np.asarray(lon) - lon0 + 180.0) % 360.0 - 180.0
    x = EARTH_RADIUS_KM * np.cos(np.deg2rad(lat0)) * np.deg2rad(dlon)
    y = EARTH_RADIUS_KM * np.deg2rad(np.asarray(lat) - lat0)
    return x, y


def nearest_cells(lat, lon, point, valid=None, k=1, max_km=np.inf) -> dict:
    """The k nearest cells (optionally only where ``valid`` is True) with equal weights."""
    x, y = local_xy_km(lat, lon, *point)
    dist = np.hypot(x, y)
    if valid is not None:
        dist = np.where(valid, dist, np.inf)
    order = np.argsort(dist, axis=None)[:k]
    cells = [tuple(int(v) for v in np.unravel_index(o, dist.shape)) for o in order if dist.flat[o] <= max_km]
    if not cells:
        raise ValueError(f"No valid cell within {max_km} km of {point}")
    if len(cells) < k:
        print(f"Warning: only {len(cells)} of {k} cells within {max_km} km of {point}")
    return {"cells": cells, "weights": [1.0 / len(cells)] * len(cells), "dist_km": [float(dist[c]) for c in cells]}


def bilinear_weights(lat, lon, point, max_iter=20) -> dict:
    """The 4 cells around ``point`` and their bilinear weights on a curvilinear grid.

    Solves (Newton) for the fractional grid position (s, t) at which the bilinear blend of the
    4 corner positions equals the point; the same blend weights are then applied to field values.
    """
    x, y = local_xy_km(lat, lon, *point)  # the point itself is at (0, 0)
    ny, nx = x.shape
    fj, fi = (float(v) for v in np.unravel_index(np.argmin(np.hypot(x, y)), x.shape))
    for _ in range(max_iter):
        j0, i0 = int(min(max(np.floor(fj), 0), ny - 2)), int(min(max(np.floor(fi), 0), nx - 2))
        s, t = fi - i0, fj - j0
        p00 = np.array([x[j0, i0], y[j0, i0]])
        p10 = np.array([x[j0, i0 + 1], y[j0, i0 + 1]])
        p01 = np.array([x[j0 + 1, i0], y[j0 + 1, i0]])
        p11 = np.array([x[j0 + 1, i0 + 1], y[j0 + 1, i0 + 1]])
        position = (1 - s) * (1 - t) * p00 + s * (1 - t) * p10 + (1 - s) * t * p01 + s * t * p11
        d_ds = (1 - t) * (p10 - p00) + t * (p11 - p01)
        d_dt = (1 - s) * (p01 - p00) + s * (p11 - p10)
        step_s, step_t = np.linalg.solve(np.column_stack([d_ds, d_dt]), -position)  # Newton step towards (0, 0)
        fi, fj = fi + step_s, fj + step_t
        if abs(step_s) + abs(step_t) < 1e-12:
            break
    j0, i0 = int(np.floor(fj)), int(np.floor(fi))
    s, t = fi - i0, fj - j0
    if not (0 <= j0 < ny - 1 and 0 <= i0 < nx - 1):
        raise ValueError(f"{point} lies outside the grid window")
    cells = [(j0, i0), (j0, i0 + 1), (j0 + 1, i0), (j0 + 1, i0 + 1)]
    weights = [(1 - s) * (1 - t), s * (1 - t), (1 - s) * t, s * t]
    return {"cells": cells, "weights": weights, "dist_km": [float(np.hypot(x[c], y[c])) for c in cells]}


def grid_rotation(lat, lon):
    """Angle (radians, counter-clockwise) from geographic east to the grid x axis, in every cell."""
    dlat = np.gradient(np.deg2rad(lat), axis=1)
    dlon = np.gradient(np.unwrap(np.deg2rad(lon), axis=1), axis=1)
    return np.arctan2(dlat, np.cos(np.deg2rad(lat)) * dlon)


def earth_relative_wind(u: xr.DataArray, v: xr.DataArray, lat, lon):
    """Rotate grid-relative (u, v) to east/north if the GRIB flag says so (Planning finding: not proven)."""
    if int(u.attrs.get("GRIB_uvRelativeToGrid", 0)) != 1:
        return u, v
    beta = xr.DataArray(grid_rotation(lat, lon), dims=("y", "x"))
    return u * np.cos(beta) - v * np.sin(beta), u * np.sin(beta) + v * np.cos(beta)


def collocate(field: xr.DataArray, selection: dict) -> pd.Series:
    """Weighted sum of ``field`` over the selected cells -> pandas Series indexed by valid_time."""
    j = xr.DataArray([c[0] for c in selection["cells"]], dims="cell")
    i = xr.DataArray([c[1] for c in selection["cells"]], dims="cell")
    weights = xr.DataArray(selection["weights"], dims="cell")
    return (field.isel(y=j, x=i) * weights).sum("cell", skipna=False).to_series()


def select_cells(invariant: xr.Dataset, station=STATION, land_point=LAND_POINT, sea_point=SEA_POINT) -> dict:
    """All cell selections of the rapid predictors (Planning.md Sections 1.2, 1.3 and 4)."""
    lat, lon = invariant["latitude"].values, invariant["longitude"].values
    land_fraction = invariant["lsm"].values
    if np.nanmax(land_fraction) > 1.0:
        raise ValueError("land_sea_mask is expected as a fraction 0..1")
    is_land, is_sea = land_fraction >= LAND_MIN, land_fraction <= SEA_MAX
    return {
        "station_land": nearest_cells(lat, lon, station, valid=is_land),
        "land_point": nearest_cells(lat, lon, land_point, valid=is_land),
        "sea_point": nearest_cells(lat, lon, sea_point, valid=is_sea),
        "land_point_mean3": nearest_cells(lat, lon, land_point, valid=is_land, k=3, max_km=SAME_SURFACE_RADIUS_KM),
        "sea_point_mean3": nearest_cells(lat, lon, sea_point, valid=is_sea, k=3, max_km=SAME_SURFACE_RADIUS_KM),
        "station_bilinear": bilinear_weights(lat, lon, station),
    }


def selection_table(invariant: xr.Dataset, selections: dict, grid_offset=(0, 0)) -> pd.DataFrame:
    """QC table: grid indices (window and full CERRA grid), position, distance, land fraction, orography, weight."""
    lat, lon = invariant["latitude"].values, invariant["longitude"].values
    land_fraction, orography = invariant["lsm"].values, invariant["orog"].values
    return pd.DataFrame([
        {
            "selection": name,
            "j": j,
            "i": i,
            "j_full_grid": grid_offset[0] + j,
            "i_full_grid": grid_offset[1] + i,
            "latitude": lat[j, i],
            "longitude": (lon[j, i] + 180.0) % 360.0 - 180.0,
            "distance_km": dist,
            "land_fraction": land_fraction[j, i],
            "orography_m": orography[j, i],
            "weight": weight,
        }
        for name, sel in selections.items()
        for (j, i), weight, dist in zip(sel["cells"], sel["weights"], sel["dist_km"])
    ])


def plot_selections(invariant: xr.Dataset, selections: dict, station=STATION, land_point=LAND_POINT,
                    sea_point=SEA_POINT, ax=None):
    """Map of the land fraction around Dunkerque with the fixed points and the chosen cells."""
    import matplotlib.pyplot as plt

    lat, lon = invariant["latitude"].values, invariant["longitude"].values
    lon = (lon + 180.0) % 360.0 - 180.0
    land_fraction = invariant["lsm"].values
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 7))
    mesh = ax.pcolormesh(lon, lat, land_fraction, cmap="BrBG_r", vmin=0, vmax=1, shading="nearest", alpha=0.8)
    ax.figure.colorbar(mesh, ax=ax, label="CERRA land fraction m")
    ax.contour(lon, lat, land_fraction, levels=[0.5], colors="k", linewidths=0.8)
    styles = {
        "station_land": ("s", "tab:red"),
        "land_point": ("s", "tab:orange"),
        "sea_point": ("s", "tab:blue"),
        "station_bilinear": ("o", "k"),
    }
    for name, (marker, color) in styles.items():
        cells = selections[name]["cells"]
        ax.scatter([lon[c] for c in cells], [lat[c] for c in cells], marker=marker, s=90,
                   facecolors="none", edgecolors=color, linewidths=2, label=f"cells: {name}")
    for label, (plat, plon) in {"station / x_c": station, "x_L": land_point, "x_S": sea_point}.items():
        ax.plot(plon, plat, "r*", ms=14)
        ax.annotate(label, (plon, plat), xytext=(6, 6), textcoords="offset points", fontsize=11)
    ax.set_xlim(station[1] - 0.35, station[1] + 0.35)
    ax.set_ylim(station[0] - 0.3, station[0] + 0.2)
    ax.set_xlabel("longitude [°E]")
    ax.set_ylabel("latitude [°N]")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("CERRA cells used for the rapid predictors")
    return ax
