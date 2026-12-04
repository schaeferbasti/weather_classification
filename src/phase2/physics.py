"""Physical helper functions for the Phase-2 predictors (Planning.md Appendices C, D and E).

Pure functions on numpy arrays / pandas Series, independent of the CERRA file layout, so that each one can
be tested against a case with a known answer.

Units: temperatures in K, pressures in Pa, distances in km on input (converted to m inside), times in UTC.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KAPPA = 0.2854  # R_d / c_p
R_D = 287.05  # J kg-1 K-1
G = 9.80665  # m s-2
OMEGA = 7.2921e-5  # s-1
EPSILON = 0.622  # R_d / R_v


# ---------------------------------------------------------------------------------------------------------
# Appendix D: humidity and stability
# ---------------------------------------------------------------------------------------------------------
def saturation_vapour_pressure(t_kelvin):
    """Bolton (1980) over liquid water, in Pa (Appendix D.2)."""
    tc = np.asarray(t_kelvin, dtype=float) - 273.15
    return 611.2 * np.exp(17.67 * tc / (tc + 243.5))


def dewpoint(t_kelvin, rh_percent):
    """Dewpoint in K from temperature and relative humidity, inverse of the Bolton formula (Appendix D.2)."""
    tc = np.asarray(t_kelvin, dtype=float) - 273.15
    rh = np.clip(np.asarray(rh_percent, dtype=float), 1e-3, None)  # RH = 0 would give log(0)
    gamma = np.log(rh / 100.0) + 17.67 * tc / (tc + 243.5)
    return 243.5 * gamma / (17.67 - gamma) + 273.15


def specific_humidity(t_kelvin, rh_percent, p_pa):
    """Specific humidity in kg/kg at pressure p (Appendix D.3)."""
    e = np.asarray(rh_percent, dtype=float) / 100.0 * saturation_vapour_pressure(t_kelvin)
    return EPSILON * e / (np.asarray(p_pa, dtype=float) - (1.0 - EPSILON) * e)


def potential_temperature(t_kelvin, p_pa):
    """theta = T (p0 / p)^kappa with p0 = 1000 hPa (Appendix D.4)."""
    return np.asarray(t_kelvin, dtype=float) * (100000.0 / np.asarray(p_pa, dtype=float)) ** KAPPA


# ---------------------------------------------------------------------------------------------------------
# Appendix E: plane fits for gradients, geostrophic wind, convergence and vorticity
# ---------------------------------------------------------------------------------------------------------
def plane_fit_operator(x_km, y_km, radius_km, valid=None):
    """Weights that turn the field values of the cells within ``radius_km`` into the plane slopes (b, c).

    Least-squares fit of f(x, y) = a + b x + c y (Appendix E.1/E.3/E.4). The fit is linear in the field
    values, so it is computed once as a (2, n_cells) matrix and then applied to every hour at once.
    Returns ``(cells, operator)``: flat indices of the cells used and the matrix giving (df/dx, df/dy) per metre.
    """
    x = np.asarray(x_km, dtype=float).ravel() * 1000.0
    y = np.asarray(y_km, dtype=float).ravel() * 1000.0
    inside = np.hypot(x, y) <= radius_km * 1000.0
    if valid is not None:
        inside &= np.asarray(valid).ravel()
    cells = np.flatnonzero(inside)
    if len(cells) < 6:
        raise ValueError(f"Only {len(cells)} cells within {radius_km} km for the plane fit")
    design = np.column_stack([np.ones(len(cells)), x[cells], y[cells]])
    return cells, np.linalg.pinv(design)[1:]  # rows: b = d/dx, c = d/dy


def apply_plane_fit(values, cells, operator):
    """Slopes (d/dx, d/dy) per metre for every time step; ``values`` has shape (time, ny, nx).

    A time step with a missing value in any used cell gives NaN (no silent refit on fewer cells).
    """
    flat = np.asarray(values, dtype=float).reshape(len(values), -1)[:, cells]
    slopes = flat @ operator.T
    slopes[np.isnan(flat).any(axis=1)] = np.nan
    return slopes[:, 0], slopes[:, 1]


def coriolis(lat_deg):
    return 2.0 * OMEGA * np.sin(np.deg2rad(lat_deg))


def geostrophic_wind(dp_dx, dp_dy, p_pa, t_kelvin, lat_deg):
    """Near-surface geostrophic wind (u_g, v_g) in m/s from MSLP slopes in Pa/m (Appendix E.2).

    rho = p / (R_d T); the virtual-temperature correction (< 1 %) is neglected.
    """
    rho = np.asarray(p_pa, dtype=float) / (R_D * np.asarray(t_kelvin, dtype=float))
    f = coriolis(lat_deg)
    return -np.asarray(dp_dy) / (f * rho), np.asarray(dp_dx) / (f * rho)


# ---------------------------------------------------------------------------------------------------------
# Appendix C: de-accumulation and cumulative / trailing quantities
# ---------------------------------------------------------------------------------------------------------
def deaccumulate(accumulated: pd.Series, lead_hour: pd.Series) -> pd.Series:
    """Hourly amounts from CERRA accumulations of forecast leads +1..+3 h (Appendix C.2).

    The value at valid time t with lead k covers (t - 1 h, t]: E = A(t) for k = 1 and A(t) - A(t - 1 h) for
    k = 2, 3, where t - 1 h must be lead k - 1 of the same cycle; otherwise the amount is NaN.
    """
    previous = accumulated.shift(freq=pd.Timedelta(hours=1)).reindex(accumulated.index)
    previous_lead = lead_hour.shift(freq=pd.Timedelta(hours=1)).reindex(lead_hour.index)
    same_cycle = previous_lead == lead_hour - 1
    amount = pd.Series(np.where(lead_hour == 1, accumulated, np.where(same_cycle, accumulated - previous, np.nan)),
                       index=accumulated.index)
    return amount.where(lead_hour.isin([1, 2, 3]))


def trailing_sum(hourly: pd.Series, hours: int) -> pd.Series:
    """Sum of the hourly amounts of the intervals ending at t, t - 1 h, ..., t - (hours - 1) h.

    Only past and current intervals (no centred window); NaN if any of the hours is missing.
    """
    full = hourly.asfreq("h")
    return full.rolling(hours, min_periods=hours).sum().reindex(hourly.index)


def trailing_stat(series: pd.Series, hours: int, how: str) -> pd.Series:
    """Mean / max / min over the values at t, t - 1 h, ..., t - (hours - 1) h (Appendix G.1)."""
    full = series.asfreq("h")
    return getattr(full.rolling(hours, min_periods=hours), how)().reindex(series.index)


def sunrise_sunset(days: pd.DatetimeIndex, point) -> pd.DataFrame:
    """Apparent sunrise and sunset (solar elevation -0.833 deg) per UTC day, NREL SPA via pvlib (Appendix D.5)."""
    from pvlib import solarposition

    days = pd.DatetimeIndex(days).normalize().unique()
    events = solarposition.sun_rise_set_transit_spa(days.tz_localize("UTC"), point[0], point[1])
    return pd.DataFrame({"sunrise": events["sunrise"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(),
                         "sunset": events["sunset"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()},
                        index=days)


def heating_since_sunrise(hourly_energy: pd.Series, point) -> pd.Series:
    """H_SW(t): energy of the hourly intervals since sunrise, held at the daily total after sunset (Appendix C.3).

    An interval (t - 1 h, t] counts when its midpoint lies between sunrise and sunset of that day (the
    midpoint rule allowed in C.3). H = 0 before sunrise. A day with a missing interval gives NaN from that
    interval on, so a gap never looks like a cloudy morning.
    """
    times = hourly_energy.index
    sun = sunrise_sunset(times, point).reindex(times.normalize())
    midpoint = times - pd.Timedelta(minutes=30)
    daytime = (midpoint >= sun["sunrise"].to_numpy()) & (midpoint <= sun["sunset"].to_numpy())
    contribution = pd.Series(np.where(daytime, hourly_energy.to_numpy(), 0.0), index=times)
    contribution[daytime & hourly_energy.isna().to_numpy()] = np.nan
    full = contribution.asfreq("h")
    day = full.index.normalize()
    # cumsum with NaN propagation within the day: once missing, missing for the rest of that day
    cumulative = full.groupby(day).cumsum()
    broken = full.isna().groupby(day).cummax()
    return cumulative.mask(broken).reindex(times)
