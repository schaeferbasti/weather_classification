"""Preliminary check on a few days of CERRA: same station-trained model, two different inputs.

For each event a model is trained on the station data without the CV block that contains the test days, then
applied to those days with station inputs and with CERRA inputs. The two test days (1-2 Oct 2013) contain no
events, so this shows false alarms and agreement only, NOT whether CERRA can find events.

Run from the repository root:

    python -m src.phase1.run_transfer_check

Outputs in ``results/phase1/station_benchmark/``: transfer_check_<model>.png and transfer_check_<model>.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.cerra.collocation import select_cells
from src.common.cerra.config import DEFAULT_DATA_DIR, DEFAULT_LABEL_FILE
from src.common.cerra.loading import load_all
from src.phase1.predictors import build_predictors
from src.phase1.station_hourly import DEFAULT_STATION_DIR, STATION_SETS, load_station_hourly
from src.common.classifiers import MODEL_NAMES
from src.common.binary_experiment import _seed, fit_predict, forward_selection, resample_training
from src.phase1.run_station_benchmark import BENCHMARK_DIR, EVENT_TITLES, MODEL_TITLES, STYLE

THRESHOLD = 0.5
INPUT_TITLES = {"station": "Station input", "cerra": "CERRA input"}


def transfer(station: pd.DataFrame, cerra: pd.DataFrame, event: str, model: str, n_resamples: int = 20,
             seed: int = 0) -> pd.DataFrame:
    """Scores for the CERRA hours, with the same selection and draws as the benchmark fold of that block."""
    test = station[station["valid_time"].isin(cerra.index)].set_index("valid_time")
    if test["block"].nunique() != 1:
        raise ValueError("The CERRA hours must lie inside one CV block")
    block = int(test["block"].iloc[0])
    train = station[station["block"] != block].reset_index(drop=True)
    y = train[f"y_{event}"].to_numpy(dtype=int)
    resampling = {"others_ratio": 1.0, "n_others": None}
    features = STATION_SETS[event]
    cols = forward_selection(train[features], y, train["block"].to_numpy(), features, model, None, resampling,
                             seed=seed + 1000 * block, threshold=THRESHOLD)["selected"]

    inputs = {"station": test, "cerra": cerra.loc[test.index]}
    scores = {name: np.zeros(len(test)) for name in inputs}
    for r in range(n_resamples):
        rows = resample_training(y, _seed(seed, r, block, 7), **resampling)
        for name, X in inputs.items():
            scores[name] += fit_predict(model, None, train.iloc[rows][cols], y[rows], X[cols], seed + r) / n_resamples
    return pd.DataFrame({"event": event, "y": test[f"y_{event}"], **scores}, index=test.index)


def plot_transfer(result: pd.DataFrame, model: str):
    events = list(result["event"].unique())
    fig, axes = plt.subplots(len(events), 1, figsize=(11, 2.5 * len(events)), sharex=True, squeeze=False,
                             layout="constrained")
    for ax, event in zip(axes.flat, events):
        rows = result[result["event"] == event]
        for name, line in (("station", "-"), ("cerra", "--")):
            ax.plot(rows.index, rows[name], line, color=STYLE[name][1], lw=2.2, label=INPUT_TITLES[name])
        ax.axhline(THRESHOLD, color="#898781", lw=1)
        false = {name: int(((rows[name] >= THRESHOLD) & (rows["y"] == 0)).sum()) for name in ("station", "cerra")}
        ax.set_title(f"{EVENT_TITLES[event]} ({int(rows['y'].sum())} event hours): false alarms in "
                     f"{len(rows)} hours: station {false['station']}, CERRA {false['cerra']}", loc="left")
        ax.set_ylim(0, 1)
        ax.set_ylabel("model score")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].text(result.index.min(), THRESHOLD + 0.04, "above this line = alarm", color="#52514e")
    axes[-1, 0].xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    fig.suptitle(f"{MODEL_TITLES[model]}: same station-trained model, two different inputs", x=0.01, ha="left",
                 fontsize=14, fontweight="bold")
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cerra-dir", type=Path, default=DEFAULT_DATA_DIR / "cerra_test")
    p.add_argument("--model", default="linear", choices=list(MODEL_NAMES))
    p.add_argument("--station-dir", type=Path, default=DEFAULT_STATION_DIR)
    p.add_argument("--label-file", type=Path, default=DEFAULT_LABEL_FILE)
    p.add_argument("--out-dir", type=Path, default=BENCHMARK_DIR)
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    data = load_all(a.cerra_dir.expanduser())
    cerra = build_predictors(data, select_cells(data["invariant"]))
    station = load_station_hourly(a.station_dir.expanduser(), a.label_file.expanduser())
    result = pd.concat([transfer(station, cerra, event, a.model) for event in EVENT_TITLES])
    result.to_csv(a.out_dir / f"transfer_check_{a.model}.csv", float_format="%.4f")
    fig = plot_transfer(result, a.model)
    fig.savefig(a.out_dir / f"transfer_check_{a.model}.png", dpi=110)
    plt.close(fig)

    for event, rows in result.groupby("event"):
        station_alarm, cerra_alarm = rows["station"] >= THRESHOLD, rows["cerra"] >= THRESHOLD
        print(f"{event:7s}: {int(rows['y'].sum())} event hours, alarms station {station_alarm.sum()}, "
              f"CERRA {cerra_alarm.sum()}, same decision {(station_alarm == cerra_alarm).sum()}/{len(rows)}")
    print(f"Written to {a.out_dir}")


if __name__ == "__main__":
    main()
