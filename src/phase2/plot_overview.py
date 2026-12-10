"""Overview figure: Phase-1 and Phase-2 CERRA against sun only and the weather station, for every classifier.

One panel per event, one line per classifier; every line compares inputs within ONE classifier only.
Nothing is recomputed, the numbers come from existing tables:

* sun, station and Phase-1 CERRA: ``reference.csv`` of ``src.phase1.run_station_benchmark --cerra-run``
  (several files are combined, e.g. one with Kumo);
* Phase-2 CERRA: the ``all`` set (Phase-1 set + all new predictor blocks) from ``summary.csv`` of one or more
  ``src.phase2.run_experiment`` folders (e.g. a separate Kumo run). A classifier without a Phase-2 run gets
  "Phase 2: not run".

All numbers are TOE on the same 10608 hours, every hour counted once. Phase 1 uses in-fold forward selection,
Phase 2 uses all predictors of the set (no selection, see src/phase2/run_experiment.py).

    python -m src.phase2.plot_overview \\
        --references results/phase1/20261130_1115/reference_with_kumo.csv \\
        --phase2-runs results/phase2/20261204_1200 [results/phase2/<kumo run>]

Output: ``results/phase2/overview_all_models.png`` (or ``--out``); ``--wide`` gives a slide version.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.paths import results_dir
from src.phase1.run_station_benchmark import EVENT_TITLES, MODEL_TITLES

STYLE = {  # label, color, marker
    "sun": ("Sun only (baseline)", "#eb6834", "o"),
    "station": ("Weather station (benchmark)", "#2a78d6", "s"),
    "cerra": ("CERRA Phase 1 (rapid set)", "#1baf7a", "D"),
    "cerra_p2": ("CERRA Phase 2 (+ all new blocks)", "#7a4fc4", "^"),
}


def load_table(references: list[Path], phase2_runs: list[Path]) -> pd.DataFrame:
    """event, model, input, TOE (%) for sun / station / cerra / cerra_p2."""
    ref = pd.concat([pd.read_csv(f) for f in references]).drop_duplicates(["event", "model", "input"], keep="last")
    parts = [ref[["event", "model", "input", "n_hours", "TOE"]]]
    for run in phase2_runs:
        s = pd.read_csv(run / "summary.csv")
        s = s[s["set"] == "all"].assign(input="cerra_p2")
        parts.append(s[["event", "model", "input", "n_hours", "TOE"]])
    table = pd.concat(parts).drop_duplicates(["event", "model", "input"], keep="last")
    if table["n_hours"].nunique() != 1:
        raise ValueError(f"Results on different hours: {sorted(table['n_hours'].unique())}")
    return table.assign(TOE=100 * table["TOE"])


def load_auc_table(reference_oofs: list[Path], phase1_runs: list[Path], phase2_runs: list[Path]) -> pd.DataFrame:
    """event, model, input, n_hours, AUC from the saved out-of-fold P(event) (threshold-free, higher = better).

    sun / station: ``run_station_benchmark --save-oof`` folders (``<event>_<input>_<model>_oof.parquet``);
    cerra: Phase-1 runs (``<event>_rapid_<model>_oof.parquet``); cerra_p2: Phase-2 runs (``<event>_<model>_all_oof``).
    Missing files are skipped, so a classifier without all four inputs is simply not drawn.
    """
    from sklearn.metrics import roc_auc_score

    patterns = [(d, "{event}_{input}_{model}_oof.parquet", ("sun", "station")) for d in reference_oofs]
    patterns += [(d, "{event}_rapid_{model}_oof.parquet", ("cerra",)) for d in phase1_runs]
    patterns += [(d, "{event}_{model}_all_oof.parquet", ("cerra_p2",)) for d in phase2_runs]
    rows, hours = [], None
    for folder, pattern, inputs in patterns:
        for event in EVENT_TITLES:
            for model in MODEL_TITLES:
                for name in inputs:
                    path = folder / pattern.format(event=event, input=name, model=model)
                    if not path.exists():
                        continue
                    oof = pd.read_parquet(path).sort_values("valid_time")
                    hours = oof["valid_time"].to_numpy() if hours is None else hours
                    if len(oof) != len(hours) or (oof["valid_time"].to_numpy() != hours).any():
                        raise ValueError(f"{path}: different hours")
                    rows.append({"event": event, "model": model, "input": name, "n_hours": len(oof),
                                 "AUC": roc_auc_score(oof["y"], oof["p_mean"])})
    table = pd.DataFrame(rows).drop_duplicates(["event", "model", "input"], keep="last")
    complete = table.groupby(["event", "model"])["input"].transform("nunique") == len(STYLE)
    return table[complete]


def _draw_row(ax, y: float, toe: pd.Series, legend: bool):
    low, high = sorted([toe["sun"], toe["station"]])
    ax.plot([low, high], [y, y], color="#e1e0d9", lw=12, solid_capstyle="butt", zorder=1)
    for name, (label, color, marker) in STYLE.items():
        if name in toe:
            ax.plot(toe[name], y, marker, color=color, ms=13, mec="#fcfcfb", zorder=3 if name.startswith("cerra") else 2,
                    label=label if legend else None)
    for name in ("sun", "station"):  # reference values above the bar, written outwards if close
        other = toe["station" if name == "sun" else "sun"]
        align = "center" if abs(toe[name] - other) >= 4 else ("right" if toe[name] < other else "left")
        ax.text(toe[name], y - 0.3, f"{toe[name]:.0f} %", ha=align, va="center", fontsize=10, color="#52514e")
    p2 = f"{toe['cerra_p2']:.0f} %" if "cerra_p2" in toe else "not run"
    ax.text(1.01, y, f"P1 {toe['cerra']:.0f} %   P2 {p2}", transform=ax.get_yaxis_transform(), va="center",
            fontsize=11)


def plot_overview(table: pd.DataFrame):
    events = [e for e in EVENT_TITLES if e in set(table["event"])]
    models = [m for m in MODEL_TITLES if m in set(table["model"])]
    fig, axes = plt.subplots(len(events), 1, figsize=(12, 1.4 + len(events) * (0.6 + 0.85 * len(models))),
                             sharex=True, layout="constrained", squeeze=False)
    for ax, event in zip(axes[:, 0], events):
        for j, model in enumerate(models):
            rows = table[(table["event"] == event) & (table["model"] == model)].set_index("input")["TOE"]
            _draw_row(ax, j, rows, legend=ax is axes[0, 0] and j == 0)
        ax.set_yticks(range(len(models)), [MODEL_TITLES[m] for m in models], fontsize=12)
        ax.set_ylim(len(models) - 0.5, -0.7)
        ax.set_title(EVENT_TITLES[event], loc="left", fontsize=13, fontweight="bold")
        ax.text(1.01, 1.0, "CERRA", transform=ax.transAxes, va="bottom", fontsize=11, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_xlim(0, max(50.0, table["TOE"].max() + 5))
    axes[-1, 0].set_xlabel("error (TOE, %), lower is better", fontsize=12)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False, fontsize=12)
    fig.suptitle("CERRA Phase 1 and Phase 2 against sun only and the weather station\n"
                 "same hours, each line one classifier; Phase 1 with predictor selection, Phase 2 all predictors",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    return fig


def plot_overview_wide(table: pd.DataFrame, metric: str = "TOE"):
    """Slide version: the three events side by side, markers only (numbers go into a table).

    ``metric`` "TOE" (%, lower is better, axis from 0) or "AUC" (higher is better, axis from 0.5 = chance).
    """
    events = [e for e in EVENT_TITLES if e in set(table["event"])]
    models = [m for m in MODEL_TITLES if m in set(table["model"])]
    fig, axes = plt.subplots(1, len(events), figsize=(13, 1.9 + 0.75 * len(models)), sharey=True,
                             layout="constrained", squeeze=False)
    for ax, event in zip(axes[0], events):
        for j, model in enumerate(models):
            toe = table[(table["event"] == event) & (table["model"] == model)].set_index("input")[metric]
            low, high = sorted([toe["sun"], toe["station"]])
            ax.plot([low, high], [j, j], color="#e1e0d9", lw=10, solid_capstyle="butt", zorder=1)
            for name, (label, color, marker) in STYLE.items():
                if name in toe:
                    ax.plot(toe[name], j, marker, color=color, ms=12, mec="#fcfcfb",
                            zorder=3 if name.startswith("cerra") else 2,
                            label=label if (ax is axes[0, 0] and j == 0) else None)
        ax.set_yticks(range(len(models)), [MODEL_TITLES[m] for m in models], fontsize=13)
        ax.set_ylim(len(models) - 0.5, -0.5)
        if metric == "AUC":
            ax.axvline(0.5, color="#b5b3ad", lw=1, ls="--", zorder=0)
            ax.set_xlim(min(0.5, np.floor(20 * table["AUC"].min()) / 20 - 0.02), 1.015)
            ax.set_xticks(np.arange(0.5, 1.01, 0.1))
            ax.set_xlabel("AUC, higher is better (0.5 = chance)", fontsize=12)
        else:
            ax.set_xlim(0, max(50.0, table["TOE"].max() + 3))
            ax.set_xlabel("TOE (%), lower is better", fontsize=12)
        ax.set_title(EVENT_TITLES[event], fontsize=15, fontweight="bold")
        ax.tick_params(axis="x", labelsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False,
               fontsize=12)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--references", type=Path, nargs="+",
                   default=[results_dir(1) / "20261130_1115" / "reference_with_kumo.csv"])
    p.add_argument("--phase2-runs", type=Path, nargs="+", default=[results_dir(2) / "20261204_1200"])
    p.add_argument("--out", type=Path, default=results_dir(2) / "overview_all_models.png")
    p.add_argument("--wide", action="store_true", help="slide version: events side by side, no numbers")
    p.add_argument("--metric", default="TOE", choices=["TOE", "AUC"],
                   help="AUC: threshold-free, from saved out-of-fold probabilities (implies --wide)")
    p.add_argument("--reference-oofs", type=Path, nargs="+", default=[results_dir(1) / "20261210_reference_oof"],
                   help="for AUC: run_station_benchmark --save-oof folders")
    p.add_argument("--phase1-runs", type=Path, nargs="+", default=[results_dir(1) / "20261130_1115"],
                   help="for AUC: Phase-1 CERRA run folders")
    a = p.parse_args()
    if a.metric == "AUC":
        table = load_auc_table(a.reference_oofs, a.phase1_runs, a.phase2_runs)
        fig = plot_overview_wide(table, "AUC")
        a.out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.out, dpi=110)
        plt.close(fig)
        pivot = table.pivot_table(index=["event", "model"], columns="input", values="AUC").reindex(columns=list(STYLE))
        pivot.round(3).to_csv(a.out.with_suffix(".csv"))
        print(pivot.round(3).to_string())
        print(f"\nWritten to {a.out}")
        return
    table = load_table(a.references, a.phase2_runs)
    fig = plot_overview_wide(table) if a.wide else plot_overview(table)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=110)
    plt.close(fig)
    table.pivot_table(index=["event", "model"], columns="input", values="TOE").round(1) \
        .to_csv(a.out.with_suffix(".csv"))
    print(table.pivot_table(index=["event", "model"], columns="input", values="TOE")
          .reindex(columns=list(STYLE)).round(1).to_string())
    print(f"\nWritten to {a.out}")


if __name__ == "__main__":
    main()
