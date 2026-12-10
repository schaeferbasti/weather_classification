"""Quick front-passage test (Planning.md Section 6.4) with the data already downloaded.

Same comparison as Phase 1, within ONE classifier: sun only / station / CERRA, plus CERRA with spatial
predictors. Same hours, Phase-0 blocks, in-fold resampling, no feature selection, every hour counted once.

Predictor sets (Table 5, Tier 1 local transitions; the objective front mask d_f, G_f is NOT done here: the
cropped domain 50-52 N, 1-4 E is too small for front detection, which needs the synoptic domain):

* ``sun``            S_sun
* ``station``        3-h changes measured at the station: dT2m_3h, dRH2m_3h, dVvec_3h, dp_3h, R3h
* ``cerra``          the same five columns from CERRA (station land cell, MSLP bilinear)
* ``cerra_spatial``  cerra + local 850-hPa theta_e gradient (plane fit within 150 km), its 3-h change,
                     the 3-h change of theta_e 850 at the station, and 850-hPa vorticity

theta_e (Bolton 1980, eq. 39) stands in for the wet-bulb potential temperature theta_w of F.4: theta_w is a
monotonic function of theta_e, so both mark the same air-mass boundaries.

    python -m src.phase2.front_test [--models linear knn lightgbm] [--label tolerant]

Outputs in ``results/phase2/<date>_front/``: summary.csv, dataset_front.parquet, front.png, run.log.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.binary_experiment import format_confusion, run_experiment
from src.common.bootstrap import paired_toe_difference
from src.common.cerra.collocation import collocate, select_cells
from src.common.cerra.config import DEFAULT_LOCAL_DIR, DEFAULT_PHASE2_DIR
from src.common.cerra.loading import load_all, load_phase2
from src.common.paths import data_dir, results_dir
from src.common.sokolov_meteo import load_meteo_dataset
from src.phase1.predictors import build_predictors, change
from src.phase1.run_experiment import LABEL_SUFFIX, SUMMARY_STATS, Tee
from src.phase1.run_station_benchmark import MODEL_TITLES
from src.phase1.station_hourly import DEFAULT_STATION_DIR
from src.phase2 import physics as ph
from src.phase2.predictors import plane_slopes

TRANSITIONS = ["dT2m_3h", "dRH2m_3h", "dVvec_3h", "dp_3h", "R3h"]
SETS = {
    "sun": ["S_sun"],
    "station": [f"st_{c}" for c in TRANSITIONS],
    "cerra": TRANSITIONS,
    "cerra_spatial": TRANSITIONS + ["G_the850", "dG_the850_3h", "dthe850_3h", "zeta850"],
}
STYLE = {"sun": ("Sun only", "#eb6834", "o"), "station": ("Station (3-h changes)", "#2a78d6", "s"),
         "cerra": ("CERRA (same 3-h changes)", "#1baf7a", "D"),
         "cerra_spatial": ("CERRA + 850-hPa θe gradient, vorticity", "#7a4fc4", "^")}


def equivalent_potential_temperature(t_kelvin, rh_percent, p_pa):
    """Bolton (1980) eq. 39, with T_L from the dewpoint (eq. 15) and the mixing ratio in g/kg."""
    t = np.asarray(t_kelvin, dtype=float)
    td = ph.dewpoint(t, rh_percent)
    e = ph.saturation_vapour_pressure(td)
    r = 1000.0 * ph.EPSILON * e / (np.asarray(p_pa, dtype=float) - e)
    t_l = 1.0 / (1.0 / (td - 56.0) + np.log(t / td) / 800.0) + 56.0
    theta = t * (100000.0 / p_pa) ** (ph.KAPPA * (1.0 - 0.28e-3 * r))
    return theta * np.exp((3.376 / t_l - 0.00254) * r * (1.0 + 0.81e-3 * r))


def vector_change(u: pd.Series, v: pd.Series, hours: int) -> pd.Series:
    return np.hypot(change(u, hours), change(v, hours))


def cerra_predictors(cerra_dir: Path, phase2_dir: Path) -> pd.DataFrame:
    data = load_all(cerra_dir, half_window=None)
    selections = select_cells(data["invariant"])
    base = build_predictors(data, selections)
    phase2 = load_phase2(phase2_dir, data["invariant"], data["window"])
    f = pd.DataFrame(index=base.index)
    f["S_sun"] = base["S_sun"]
    f["dT2m_3h"] = base["dT2m_3h"]
    f["dRH2m_3h"] = change(base["RH2m"], 3)
    f["dVvec_3h"] = vector_change(base["u10"], -base["Un10"], 3)
    f["dp_3h"] = base["dp_3h"]
    lead = pd.Series(phase2["accum"]["lead_hour"].values, index=phase2["accum"].indexes["valid_time"])
    rain = ph.deaccumulate(collocate(phase2["accum"]["tp"], selections["station_land"]), lead)
    f["R3h"] = ph.trailing_sum(rain, 3).reindex(f.index)

    pl = phase2["pl850"]
    the = equivalent_potential_temperature(pl["t"], pl["r"], 85000.0)
    the = pl["t"].copy(data=the)
    dx, dy, n = plane_slopes(the, data["invariant"], 150.0)
    f["G_the850"] = np.hypot(dx, dy).reindex(f.index) * 1e5  # K per 100 km
    f["dG_the850_3h"] = change(f["G_the850"], 3)
    f["dthe850_3h"] = change(collocate(the, selections["station_bilinear"]).reindex(f.index), 3)
    print(f"theta_e 850 gradient: plane fit with {n} cells")
    return f


def station_predictors(station_dir: Path) -> pd.DataFrame:
    raw, _ = load_meteo_dataset(station_dir, drop_nan_rows=False)
    rain3h = raw["Rain"].asfreq("15min").rolling(12, min_periods=12).sum()  # 15-min amounts, (t-3h, t]
    obs = raw[raw.index.minute == 0]
    s = pd.DataFrame(index=obs.index)
    s["st_dT2m_3h"] = change(obs["T"], 3)
    s["st_dRH2m_3h"] = change(obs["Hum"], 3)
    s["st_dVvec_3h"] = vector_change(obs["UWind"], obs["VWind"], 3)
    s["st_dp_3h"] = change(obs["Pres"] * 100.0, 3)
    s["st_R3h"] = rain3h.reindex(s.index)
    return s


def plot(summary: pd.DataFrame):
    models = [m for m in MODEL_TITLES if m in set(summary["model"])]
    fig, ax = plt.subplots(figsize=(10, 1.8 + 0.8 * len(models)), layout="constrained")
    for j, model in enumerate(models):
        toe = 100 * summary[summary["model"] == model].set_index("set")["TOE"]
        low, high = sorted([toe["sun"], toe["station"]])
        ax.plot([low, high], [j, j], color="#e1e0d9", lw=10, solid_capstyle="butt", zorder=1)
        for name, (label, color, marker) in STYLE.items():
            ax.plot(toe[name], j, marker, color=color, ms=12, mec="#fcfcfb", zorder=3,
                    label=label if j == 0 else None)
    ax.set_yticks(range(len(models)), [MODEL_TITLES[m] for m in models], fontsize=12)
    ax.set_ylim(len(models) - 0.5, -0.5)
    ax.set_xlim(0, max(55.0, 100 * summary["TOE"].max() + 3))
    ax.set_xlabel("TOE (%), lower is better", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False, fontsize=11)
    fig.suptitle("Front passage: quick test, each line one classifier", x=0.01, ha="left", fontsize=13,
                 fontweight="bold")
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, default=data_dir(2) / "cerra_dataset" / "dataset.parquet",
                   help="Phase-2 dataset: hours, blocks and labels")
    p.add_argument("--cerra-dir", type=Path, default=DEFAULT_LOCAL_DIR)
    p.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    p.add_argument("--station-dir", type=Path, default=DEFAULT_STATION_DIR)
    p.add_argument("--models", nargs="+", default=["linear", "knn", "lightgbm"])
    p.add_argument("--label", default="tolerant", choices=list(LABEL_SUFFIX))
    p.add_argument("--n-resamples", type=int, default=20)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=None)
    a = p.parse_args()

    out_dir = a.out_dir or results_dir(2) / f"{datetime.now():%Y%m%d}_front"
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(out_dir / "run.log")
    print(f"Front quick test, {datetime.now():%Y-%m-%d %H:%M}\nSettings: {vars(a)}\n")

    target = f"y_front{LABEL_SUFFIX[a.label]}"
    base = pd.read_parquet(a.dataset)[["valid_time", "block", target, "zeta850"]]
    feats = cerra_predictors(a.cerra_dir, a.phase2_dir).join(station_predictors(a.station_dir))
    df = base.merge(feats, left_on="valid_time", right_index=True, how="left")
    df = df.sort_values("valid_time").reset_index(drop=True)
    df.to_parquet(out_dir / "dataset_front.parquet", index=False)
    cols = sorted({c for s in SETS.values() for c in s})
    print(f"{len(df)} hours, {int(df[target].sum())} front hours on {df.loc[df[target] == 1, 'valid_time'].dt.date.nunique()} days")
    print("Missing values per column:", df[cols].isna().sum()[lambda s: s > 0].to_dict())
    print("CERRA vs station, correlation of the same 3-h change:",
          {c: round(df[c].corr(df[f'st_{c}']), 2) for c in TRANSITIONS})

    y = df[target].to_numpy(dtype=int)
    rows = []
    for model in a.models:
        predicted = {}
        for name, features in SETS.items():
            print(f"\n--- {model} / {name}: {features}", flush=True)
            res = run_experiment(df, target, features, model, None, n_resamples=a.n_resamples,
                                 feature_selection="none", seed=a.seed)
            print(format_confusion(res["cm"]))
            predicted[name] = res["oof"]["p_mean"].to_numpy() >= 0.5
            rows.append({"model": model, "set": name, "features": " ".join(features), "n_hours": res["n_rows"],
                         "n_events": res["n_events"]} | {s: res["bagged"][s] for s in SUMMARY_STATS})
        for a_name, b_name in [("station", "cerra"), ("cerra", "cerra_spatial"), ("station", "cerra_spatial")]:
            d = paired_toe_difference(y, predicted[a_name], predicted[b_name], df["valid_time"], n_boot=a.n_boot,
                                      seed=a.seed)
            rows.append({"model": model, "set": f"{b_name} - {a_name}", "dTOE": d["diff"], "dTOE_low": d["low"],
                         "dTOE_high": d["high"]})
            print(f"    {b_name} - {a_name}: {100 * d['diff']:+.1f} points [{100 * d['low']:+.1f}, "
                  f"{100 * d['high']:+.1f}]")
        pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)

    summary = pd.DataFrame(rows)
    fig = plot(summary[summary["set"].isin(SETS)])
    fig.savefig(out_dir / "front.png", dpi=110)
    plt.close(fig)
    print("\n" + summary[["model", "set", "TOE", "PA_event", "UA_event", "dTOE", "dTOE_low", "dTOE_high"]]
          .round(3).to_string(index=False))
    print(f"\nResults in {out_dir}")


if __name__ == "__main__":
    main()
