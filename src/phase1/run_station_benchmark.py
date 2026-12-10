"""Reference figure of Phase 1: sun only (baseline) vs. weather station (benchmark) vs. CERRA.

Within one figure only the input changes. The classifier, hours, blocks, labels and settings stay the same.

Run from the repository root:

    python -m src.phase1.run_station_benchmark                                    # sun and station, all but Kumo
    python -m src.phase1.run_station_benchmark --cerra-run results/phase1/<run>   # adds CERRA as the third point
    python -m src.phase1.run_station_benchmark --from-csv results/phase1/station_benchmark/reference.csv
                                                                                  # only redraw the figures

Kumo is slow, so it only runs when named (``--models linear knn lightgbm kumo``). Its predictors are then
selected with the linear model, as recommended for ``src.phase1.run_experiment``.

With ``--cerra-run`` the settings, hours and blocks are read from that run, so the references are recomputed
to match it (this also works for a run on a part of the period). The figures are then written into that folder.

Outputs, in ``results/phase1/station_benchmark/`` or in the CERRA run folder:
    reference_<model>.png       one figure per classifier
    reference_all_models.png    all classifiers in one figure (one panel per event, one line per classifier)
    reference.csv           TOE, share of events caught and share of alarms that are true
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.common.cerra.config import DEFAULT_LABEL_FILE
from src.phase1.station_hourly import DEFAULT_STATION_DIR, STATION_SETS, load_station_hourly
from src.common.classifiers import MODEL_NAMES
from src.common.binary_experiment import run_experiment

from src.common.paths import results_dir

BENCHMARK_DIR = results_dir(1) / "station_benchmark"
EVENT_TITLES = {"breeze": "Sea breeze", "fog": "Fog", "hwe": "High wind"}
MODEL_TITLES = {"linear": "Linear", "knn": "KNN", "lightgbm": "LightGBM", "kumo": "Kumo-Tabular"}
SELECTION_MODEL = {"kumo": "linear"}  # forward selection with Kumo itself takes far too long
# input -> (legend, color, marker, label offset)
STYLE = {"sun": ("Sun only (baseline)", "#eb6834", "o", -0.2),
         "station": ("Weather station (benchmark)", "#2a78d6", "s", -0.2),
         "cerra": ("CERRA", "#1baf7a", "D", 0.32)}


def compare_inputs(station: pd.DataFrame, event: str, model: str, cerra_run: Path | None = None,
                   oof_dir: Path | None = None) -> list[dict]:
    """Bagged scores (every hour counted once) of the sun, the station and, if given, CERRA.

    With ``oof_dir`` the out-of-fold P(event) of sun and station are saved as ``<event>_<input>_<model>_oof.parquet``
    (needed for threshold-free measures such as AUC, src/phase2/plot_overview.py --metric auc)."""
    df, target, settings, cerra = station, f"y_{event}", {"fs_model": SELECTION_MODEL.get(model)}, None
    if cerra_run is not None:
        stem = cerra_run / f"{event}_rapid_{model}"
        cerra = json.loads(stem.with_suffix(".json").read_text())
        oof = pd.read_parquet(f"{stem}_oof.parquet")
        target = cerra["target"]
        df = oof[["valid_time", "block"]].merge(station.drop(columns="block"), on="valid_time")
        if df[target].tolist() != oof["y"].tolist():
            raise ValueError(f"{stem}: hours or labels differ from the station data")
        settings = {key: cerra[key] for key in ("params", "n_resamples", "others_ratio", "n_others",
                                                "feature_selection", "fs_model", "threshold", "seed")}

    inputs = {"sun": ["S_sun"], "station": STATION_SETS[event]}
    scores = {}
    for name, cols in inputs.items():
        res = run_experiment(df, target, cols, model, verbose=False, **settings)
        scores[name] = res["bagged"]
        if oof_dir is not None:
            res["oof"].to_parquet(oof_dir / f"{event}_{name}_{model}_oof.parquet", index=False)
    if cerra is not None:
        scores["cerra"] = cerra["bagged"]
    return [{"event": event, "model": model, "input": name, "n_hours": len(df), "n_events": int(df[target].sum()),
             "TOE": s["TOE"], "caught": s["PA_event"], "true_alarms": s["UA_event"]} for name, s in scores.items()]


def _draw_row(ax, y: float, error: pd.Series, legend: bool, fontsize: int = 12):
    """One dumbbell: grey bar between sun and station, a marker per input, the error written next to it."""
    low, high = sorted([error["sun"], error["station"]])
    ax.plot([low, high], [y, y], color="#e1e0d9", lw=12, solid_capstyle="butt", zorder=1)
    for name, (label, color, marker, offset) in STYLE.items():
        if name not in error:
            continue
        ax.plot(error[name], y, marker, color=color, ms=14, mec="#fcfcfb", label=label if legend else None)
        text = f"CERRA {error[name]:.0f} %" if name == "cerra" else f"{error[name]:.0f} %"
        align = "center"
        if name != "cerra" and high - low < 4:  # close points: write the two labels outwards
            other = error["station" if name == "sun" else "sun"]
            align = "right" if (error[name], name) < (other, "station" if name == "sun" else "sun") else "left"
        ax.text(error[name], y + offset, text, ha=align, va="center", fontsize=fontsize)
    if "cerra" not in error:
        ax.text((low + high) / 2, y + 0.32, "CERRA: ?", ha="center", va="center", color="#52514e",
                fontsize=fontsize)


def _x_limit(table: pd.DataFrame) -> float:
    return max(50.0, 100 * table["TOE"].max() + 5)


def plot_references(table: pd.DataFrame, model: str):
    """One line per event with the error of every input, lower is better."""
    events = list(table["event"].unique())
    fig, ax = plt.subplots(figsize=(11, 1.7 + 1.2 * len(events)), layout="constrained")
    for i, event in enumerate(events):
        _draw_row(ax, i, 100 * table[table["event"] == event].set_index("input")["TOE"], legend=i == 0)
    ax.set_yticks(range(len(events)), [EVENT_TITLES[e] for e in events], fontsize=12)
    ax.set_ylim(len(events) - 0.4, -0.6)
    ax.set_xlim(0, _x_limit(table))
    ax.set_xlabel("error (TOE, %), lower is better", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False, fontsize=12)
    fig.suptitle(f"{MODEL_TITLES[model]}: how close does CERRA get to the weather station?", x=0.01, ha="left",
                 fontsize=14, fontweight="bold")
    return fig


def plot_all_models(table: pd.DataFrame):
    """One panel per event, one line per classifier. Each line compares inputs within one classifier only."""
    events = list(table["event"].unique())
    models = [m for m in MODEL_TITLES if m in set(table["model"])]
    fig, axes = plt.subplots(len(events), 1, figsize=(11, 1.2 + len(events) * (0.6 + 0.85 * len(models))),
                             sharex=True, layout="constrained", squeeze=False)
    for ax, event in zip(axes[:, 0], events):
        for j, model in enumerate(models):
            rows = table[(table["event"] == event) & (table["model"] == model)]
            _draw_row(ax, j, 100 * rows.set_index("input")["TOE"], legend=ax is axes[0, 0] and j == 0,
                      fontsize=11)
        ax.set_yticks(range(len(models)), [MODEL_TITLES[m] for m in models], fontsize=12)
        ax.set_ylim(len(models) - 0.4, -0.6)
        ax.set_title(EVENT_TITLES[event], loc="left", fontsize=13, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_xlim(0, _x_limit(table))
    axes[-1, 0].set_xlabel("error (TOE, %), lower is better", fontsize=12)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False,
               fontsize=12)
    fig.suptitle("All classifiers: how close does CERRA get to the weather station?", x=0.01, ha="left",
                 fontsize=14, fontweight="bold")
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=["linear", "knn", "lightgbm"], choices=list(MODEL_NAMES))
    p.add_argument("--events", nargs="+", default=list(EVENT_TITLES), choices=list(EVENT_TITLES))
    p.add_argument("--cerra-run", type=Path, default=None, help="output folder of src.phase1.run_experiment")
    p.add_argument("--station-dir", type=Path, default=DEFAULT_STATION_DIR)
    p.add_argument("--label-file", type=Path, default=DEFAULT_LABEL_FILE)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--from-csv", type=Path, default=None,
                   help="redraw the figures from an existing reference.csv, nothing is recomputed")
    p.add_argument("--save-oof", action="store_true",
                   help="also save the out-of-fold P(event) of sun and station (for AUC)")
    a = p.parse_args()
    out_dir = a.out_dir or a.cerra_run or (a.from_csv.parent if a.from_csv else BENCHMARK_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    if a.from_csv is not None:
        result = pd.read_csv(a.from_csv)
    else:
        station = load_station_hourly(a.station_dir.expanduser(), a.label_file.expanduser())
        result = pd.DataFrame([row for model in a.models for event in a.events
                               for row in compare_inputs(station, event, model, a.cerra_run,
                                                         out_dir if a.save_oof else None)])
        result.to_csv(out_dir / "reference.csv", index=False, float_format="%.4f")
    for model in result["model"].unique():
        fig = plot_references(result[result["model"] == model], model)
        fig.savefig(out_dir / f"reference_{model}.png", dpi=110)
        plt.close(fig)
    if result["model"].nunique() > 1:
        fig = plot_all_models(result)
        fig.savefig(out_dir / "reference_all_models.png", dpi=110)
        plt.close(fig)
    print(result.round(3).to_string(index=False))
    print(f"\nWritten to {out_dir}")


if __name__ == "__main__":
    main()
