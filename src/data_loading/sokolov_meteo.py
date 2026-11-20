"""
Build the predictor matrix exactly like the MATLAB script
``FindOptimalSequence_PlusSmooth_MyCV_20190501.m`` (Sokolov et al., 2020, JTECH).

MATLAB reference (line numbers of the .m file):
    82-93    UWind/VWind + 13 basic predictors
    104-129  2-h moving averages (UseAvgData)
    137-152  filtering by lidar dates (FilterByLidarDates / UseLidarData)
    154-205  lidar predictors (raw heights or 3 EOFs of U, V, W, UV)
    211-240  TypeOfEvent -> all other event codes are merged into class 0 ("others")
    390-392  rows with NaN are removed
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

METEO_MAT = "MeteoUSAClassified20130707_20140915_PlusFrontsPassage.mat"
LIDAR_MAT = "LidarData_InterpDatesUSA_20171208.mat"

# EventFlag codes in the .mat file
EVENT_CODES = {"Breeze": 1, "Fog": 2, "Storm": 3, "Front": 4}
CLASS_NAMES = {0: "Others", 1: "Breeze", 2: "Fog", 3: "HWE", 4: "Front"}

# MATLAB names (paper names in brackets): SigZ [SigW], Hum [RH], Pres [P], SolarRad [R], Rain [RF]
BASIC_NAMES = ["HorWind", "DirWind", "UWind", "VWind", "Pres", "Rain", "SolarRad",
               "T", "Hum", "Ustar", "SigZ", "HF", "MF"]
AVG_NAMES = ["HorWind2h", "DirWind2h", "UWind2h", "VWind2h", "Pres2h", "Rain2h",
             "SolarRad2h", "T2h", "Hum2h"]


def matlab_smooth_moving(y: np.ndarray, span: int = 9) -> np.ndarray:
    """Port of MATLAB ``smooth(y, span, 'moving')`` (Curve Fitting Toolbox).

    Centered moving average; the window shrinks symmetrically at both ends
    (1, 3, 5, 7, 9, ..., 9, 7, 5, 3, 1 points). NaNs are ignored, i.e. the mean of the
    non-NaN values inside the window is returned (MATLAB: ratio of two smoothed sequences).
    """
    y = np.asarray(y, dtype=float).ravel()
    n = y.size
    span = min(int(span), n)
    width = span - 1 + span % 2  # force odd
    half = width // 2
    nan = np.isnan(y)
    y0 = np.where(nan, 0.0, y)
    cs_y = np.concatenate([[0.0], np.cumsum(y0)])
    cs_n = np.concatenate([[0.0], np.cumsum(~nan)])
    i = np.arange(n)
    h = np.minimum(half, np.minimum(i, n - 1 - i))
    lo, hi = i - h, i + h + 1
    num = cs_y[hi] - cs_y[lo]
    den = cs_n[hi] - cs_n[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def _datenum_to_datetime64(datenum: np.ndarray) -> np.ndarray:
    """MATLAB datenum -> numpy datetime64[s], rounded to the nearest second
    (datevec in MATLAB also absorbs the floating point noise of datenums)."""
    unix_seconds = np.round((np.asarray(datenum, dtype=float).ravel() - 719529.0) * 86400.0)
    return unix_seconds.astype("int64").astype("datetime64[s]")


def _matlab_pca_scores(X: np.ndarray, n_components: int) -> np.ndarray:
    """Scores of MATLAB ``pca(X)`` (centered, not scaled, MATLAB sign convention).
    The sign does not matter for KNN, it is only kept for 1:1 comparability."""
    Xc = X - X.mean(axis=0)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    coeff = vt.T
    idx = np.argmax(np.abs(coeff), axis=0)
    coeff = coeff * np.sign(coeff[idx, np.arange(coeff.shape[1])])
    return (Xc @ coeff)[:, :n_components]


def load_meteo_dataset(
        data_dir: str | Path,
        use_avg_data: bool = False,
        use_lidar_data: bool = False,
        use_lidar_eof: bool = True,
        filter_by_lidar_dates: bool = False,
        type_of_event: str = "Breeze Fog Storm",
        drop_nan_rows: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return ``(X, y)`` in chronological order (15-min time step, DatetimeIndex).

    ``y`` uses the MATLAB codes 0=others, 1=breeze, 2=fog, 3=storm/HWE (4=front only
    if requested via ``type_of_event``). Column order == MATLAB ``PredictorNames``;
    this matters because ties in the greedy search are resolved by column order.
    """
    data_dir = Path(data_dir)
    m = loadmat(data_dir / METEO_MAT)
    col = {k: np.asarray(m[k], dtype=float).ravel() for k in
           ["HorWind", "DirWind", "Pres", "Rain", "SolarRad", "T", "Hum", "Ustar", "Zsig", "hf", "mf"]}
    hor, direc = col["HorWind"], col["DirWind"]
    u = -hor * np.sin(np.pi / 180.0 * direc)
    v = -hor * np.cos(np.pi / 180.0 * direc)

    data = {
        "HorWind": hor, "DirWind": direc, "UWind": u, "VWind": v, "Pres": col["Pres"],
        "Rain": col["Rain"], "SolarRad": col["SolarRad"], "T": col["T"], "Hum": col["Hum"],
        "Ustar": col["Ustar"], "SigZ": col["Zsig"], "HF": col["hf"], "MF": col["mf"],
    }

    if use_avg_data:  # smoothing is done on the complete, uninterrupted time series
        u2h, v2h = matlab_smooth_moving(u), matlab_smooth_moving(v)
        data.update({
            "HorWind2h": matlab_smooth_moving(hor),
            "DirWind2h": 180.0 / np.pi * np.arctan2(u2h, v2h) + 180.0,
            "UWind2h": u2h,
            "VWind2h": v2h,
            "Pres2h": matlab_smooth_moving(col["Pres"]),
            "Rain2h": matlab_smooth_moving(col["Rain"]),
            "SolarRad2h": matlab_smooth_moving(col["SolarRad"]),
            "T2h": matlab_smooth_moving(col["T"]),
            "Hum2h": matlab_smooth_moving(col["Hum"]),
        })

    vec = np.asarray(m["vecDateTimeUSA"], dtype=int)
    time = pd.to_datetime(pd.DataFrame(vec, columns=["year", "month", "day", "hour", "minute", "second"]))
    X = pd.DataFrame(data, index=pd.DatetimeIndex(time, name="time"))
    y = pd.Series(np.asarray(m["EventFlag"]).ravel().astype(int), index=X.index, name="Event")

    if use_lidar_data:
        filter_by_lidar_dates = True  # MATLAB line 137-139

    if filter_by_lidar_dates or use_lidar_data:
        lid = loadmat(data_dir / LIDAR_MAT)
        lidar_time = _datenum_to_datetime64(lid["numDateTimeLidarInterpUSA"])
        keep = np.isin(X.index.values.astype("datetime64[s]"), lidar_time)
        X, y = X.loc[keep], y.loc[keep]
        if not np.array_equal(X.index.values.astype("datetime64[s]"), lidar_time):
            raise ValueError("Lidar dates are not aligned with the anemometer dates.")

        if use_lidar_data:
            if not use_lidar_eof:
                z = np.asarray(lid["inZ"]).ravel()
                for i in range(lid["UV_LidarInterpUSA"].shape[1]):
                    X[f"UVLidar{z[i]}"] = lid["UV_LidarInterpUSA"][:, i]
                    X[f"DirLidar{z[i]}"] = lid["Dir_LidarInterpUSA"][:, i]
                    X[f"ULidar{z[i]}"] = lid["U_LidarInterpUSA"][:, i]
                    X[f"VLidar{z[i]}"] = lid["V_LidarInterpUSA"][:, i]
                    X[f"WLidar{z[i]}"] = lid["W_LidarInterpUSA"][:, i]
            else:
                for comp in ["U", "V", "W", "UV"]:
                    scores = _matlab_pca_scores(np.asarray(lid[f"{comp}_LidarInterpUSA"], dtype=float), 3)
                    for e in range(3):
                        X[f"{comp}-EOF{e + 1}"] = scores[:, e]

    # TypeOfEvent: keep requested events, everything else -> 0 ("others")
    if "All" not in type_of_event:
        keep_codes = [code for name, code in EVENT_CODES.items() if name in type_of_event]
        if not keep_codes:
            raise ValueError(f"TypeOfEvent '{type_of_event}' does not contain a valid event.")
        y = y.where(y.isin(keep_codes), 0)

    if drop_nan_rows:
        ok = ~X.isna().any(axis=1)
        X, y = X.loc[ok], y.loc[ok]

    return X, y
