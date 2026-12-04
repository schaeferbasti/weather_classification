"""Phase-2 experiment: what does each block of new predictors add to the Phase-1 set?

Design (Planning.md Section 6.1: "add H_SW, LTS and the pressure gradient one block at a time so that their
incremental skill is identifiable"), for every event and classifier:

1. ``base``      the Phase-1 rapid set;
2. ``+<block>``  the rapid set plus ONE block of related predictors (``BLOCKS``), for every block whose
                 columns are in the dataset;
3. ``all``       the rapid set plus all available blocks (the full Tier-2 model).

Everything else is the Phase-1 method (src/common/binary_experiment.py): Phase-0 blocks, in-fold "others"
resampling, threshold 0.5, every hour counted once (Appendix G.4). The resampling draws depend only on the
seed, so all runs of an event see the same training rows and are paired hour by hour.

**No feature selection by default** (``--fs none``): every run uses all predictors of its set, so the
difference between two runs comes only from the added block. With the in-fold forward selection of Phase 1
(``--fs forward``) even a useless block can change the result, because it changes the path of the greedy
search (tested: a constant column moved the fog TOE by 0.3 points with selection, by exactly 0 without).
So ``base`` uses all rapid predictors and can differ a little from the Phase-1 result with selection.

Added value of a block = TOE(+block) - TOE(base) on the same hours, negative = better, with a 95 % interval
from a paired bootstrap over days (src/common/bootstrap.py). With 43 / 20 / 10 event days, a block only
counts as helpful if the whole interval is below zero.

Run from the repository root after ``python -m src.phase2.build_dataset``:

    python -m src.phase2.run_experiment                                    # linear, KNN, LightGBM
    python -m src.phase2.run_experiment --events breeze --models linear     # a subset
    python -m src.phase2.run_experiment --dataset data/phase2/cerra_dataset_phase1_fields/dataset.parquet

Outputs in ``results/phase2/<timestamp>/``: summary.csv (one row per event / model / set: TOE, kappa, ... and
the added value with its interval), added_value_<model>.png, per-run JSON and out-of-fold probabilities, run.log.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.common.binary_experiment import format_confusion, run_experiment
from src.common.bootstrap import paired_toe_difference
from src.common.classifiers import DEFAULT_PARAMS, MODEL_NAMES
from src.common.paths import data_dir, results_dir
from src.phase1.predictors import RAPID_SETS
from src.phase1.run_experiment import LABEL_SUFFIX, SUMMARY_STATS, Tee, to_json
from src.phase1.run_station_benchmark import EVENT_TITLES, MODEL_TITLES, SELECTION_MODEL

# Blocks of related Tier-2 predictors (Planning Tables 2-4 and G1). Group A needs only the Phase-1 download.
BLOCKS = {
    "breeze": {
        "transition": ["dUn10_1h", "dT_LS_3h"],       # A: onset of the wind / contrast change (G1)
        "pressure": ["gradn_p"],                      # A: cross-coast pressure forcing (E.1)
        "convergence": ["conv10"],                    # A: breeze-front convergence (E.3)
        "heating": ["H_SW"],                          # B: solar heating since sunrise (C.3)
        "stability": ["LTS850"],                      # B: boundary-layer depth control (D.4)
        "skin": ["dT_sk"],                            # B: land-sea skin contrast (F.1)
    },
    "fog": {
        "history": ["RH2m_max3h", "DTd_min3h", "V10_mean3h"],  # A: 3-h saturation and wind history (G1)
        "shear": ["dV100_10"],                        # A: vertical mixing proxy
        "cooling": ["C_LW3h"],                        # B: radiative cooling (C.4)
        "rain": ["R6h"],                              # B: wet surface (C.4)
        "moisture": ["q925"],                         # B: moisture aloft (D.3)
        "air-sea": ["T2mL_TskS"],                     # B: advection-fog contrast
    },
    "hwe": {
        "persistence": ["dp_6h", "G10_max3h", "V925_mean3h"],  # A: G1
        "mixing": ["dV925_10", "LTS925"],             # A: downward momentum and stability
        "synoptic": ["gradp_syn", "Vg"],              # A: pressure-gradient forcing (E.1, E.2)
        "vorticity": ["zeta850"],                     # B: cyclonic flow (E.4)
    },
}


def predictor_sets(event: str, columns, only: list[str] | None = None) -> dict:
    """base, +block for every block with all its columns in the dataset, and all of them together."""
    base = RAPID_SETS[event]
    blocks = {name: cols for name, cols in BLOCKS[event].items()
              if all(c in columns for c in cols) and (only is None or name in only)}
    missing = [name for name, cols in BLOCKS[event].items() if not all(c in columns for c in cols)]
    sets = {"base": list(base)}
    sets |= {f"+{name}": base + [c for c in cols if c not in base] for name, cols in blocks.items()}
    if len(blocks) > 1:
        sets["all"] = list(dict.fromkeys(base + [c for cols in blocks.values() for c in cols]))
    return sets, missing


def plot_added_value(table: pd.DataFrame, model: str, subtitle: str = ""):
    """Per event: TOE difference to the Phase-1 set with its 95 % day-bootstrap interval."""
    events = [e for e in EVENT_TITLES if e in set(table["event"])]
    heights = [len(table[table["event"] == e]) for e in events]
    fig, axes = plt.subplots(len(events), 1, figsize=(9, 1.2 + 0.42 * sum(heights) + 0.6 * len(events)),
                             gridspec_kw={"height_ratios": heights}, squeeze=False, layout="constrained")
    for ax, event in zip(axes[:, 0], events):
        rows = table[(table["event"] == event) & (table["set"] != "base")].reset_index(drop=True)
        base_toe = 100 * table[(table["event"] == event) & (table["set"] == "base")]["TOE"].iloc[0]
        ax.axvline(0, color="#898781", lw=1)
        for i, r in rows.iterrows():
            helps = r["dTOE_high"] < 0
            color = "#2a78d6" if helps else "#b5b3ad"
            ax.plot([100 * r["dTOE_low"], 100 * r["dTOE_high"]], [i, i], color=color, lw=3, solid_capstyle="butt")
            ax.plot(100 * r["dTOE"], i, "o", color=color, ms=9, mec="#fcfcfb")
            ax.text(1.01, i, f"TOE {100 * r['TOE']:.1f} %", transform=ax.get_yaxis_transform(), va="center",
                    fontsize=10, color="#52514e")
        ax.set_yticks(range(len(rows)), rows["set"])
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_title(f"{EVENT_TITLES[event]}: Phase-1 set TOE {base_toe:.1f} %", loc="left", fontsize=12)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1, 0].set_xlabel("change in TOE against the Phase-1 set (percentage points), left = better")
    fig.suptitle(f"{MODEL_TITLES[model]}: what each predictor block adds (blue: whole 95 % interval below 0)"
                 + (f"\n{subtitle}" if subtitle else ""), x=0.01, ha="left", fontsize=13, fontweight="bold")
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, default=data_dir(2) / "cerra_dataset" / "dataset.parquet")
    p.add_argument("--events", nargs="+", default=list(EVENT_TITLES), choices=list(EVENT_TITLES))
    p.add_argument("--models", nargs="+", default=["linear", "knn", "lightgbm"], choices=list(MODEL_NAMES))
    p.add_argument("--blocks", nargs="+", default=None, help="only these block names (default: all available)")
    p.add_argument("--label", default="tolerant", choices=list(LABEL_SUFFIX))
    p.add_argument("--n-resamples", type=int, default=20)
    p.add_argument("--others-ratio", type=float, default=1.0)
    p.add_argument("--fs", default="none", choices=["forward", "none"],
                   help="none (default): all predictors of each set; forward: in-fold selection as in Phase 1")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--knn-k", type=int, default=DEFAULT_PARAMS["knn"]["n_neighbors"])
    p.add_argument("--n-boot", type=int, default=2000, help="bootstrap samples over days")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=None)
    a = p.parse_args()

    out_dir = a.out_dir or results_dir(2) / datetime.now().strftime("%Y%m%d_%H%M")
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(out_dir / "run.log")
    print(f"Phase-2 experiment, {datetime.now():%Y-%m-%d %H:%M}\nSettings: {vars(a)}\n")
    df = pd.read_parquet(a.dataset).sort_values("valid_time").reset_index(drop=True)
    print(f"{len(df)} hours, {df['valid_time'].min()} .. {df['valid_time'].max()}")
    params = {"linear": None, "knn": {"n_neighbors": a.knn_k}, "lightgbm": None, "kumo": None}

    rows = []
    for event in a.events:
        target = f"y_{event}{LABEL_SUFFIX[a.label]}"
        sets, missing = predictor_sets(event, df.columns, a.blocks)
        print(f"\n=== {event}: {int(df[target].sum())} event hours; sets {list(sets)}"
              + (f"; blocks without data: {missing}" if missing else ""))
        y = df[target].to_numpy(dtype=int)
        for model in a.models:
            predicted = {}
            for set_name, features in sets.items():
                print(f"\n--- {event} / {model} / {set_name}: {features}", flush=True)
                res = run_experiment(df, target, features, model, params[model], n_resamples=a.n_resamples,
                                     others_ratio=a.others_ratio, feature_selection=a.fs,
                                     fs_model=SELECTION_MODEL.get(model), threshold=a.threshold, seed=a.seed)
                print(format_confusion(res["cm"]))
                stem = f"{event}_{model}_{set_name.lstrip('+').replace('-', '_')}"
                res["oof"].to_parquet(out_dir / f"{stem}_oof.parquet", index=False)
                (out_dir / f"{stem}.json").write_text(json.dumps(
                    to_json({k: v for k, v in res.items() if k != "oof"} | {"event": event, "set": set_name}),
                    indent=2))
                predicted[set_name] = res["oof"]["p_mean"].to_numpy() >= a.threshold
                row = {"event": event, "model": model, "set": set_name, "fs": a.fs, "features": " ".join(features),
                       "n_hours": res["n_rows"], "n_events": res["n_events"]}
                row |= {stat: res["bagged"][stat] for stat in SUMMARY_STATS}
                if set_name != "base":
                    d = paired_toe_difference(y, predicted["base"], predicted[set_name], df["valid_time"],
                                              n_boot=a.n_boot, seed=a.seed)
                    row |= {"dTOE": d["diff"], "dTOE_low": d["low"], "dTOE_high": d["high"],
                            "share_better": d["share_b_better"]}
                    print(f"    added value: {100 * d['diff']:+.1f} points [{100 * d['low']:+.1f}, "
                          f"{100 * d['high']:+.1f}] ({d['n_days']} days)")
                rows.append(row)
                pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)  # saved after every run

    summary = pd.DataFrame(rows)
    for model in a.models:
        selection = "in-fold forward selection" if a.fs == "forward" else "all predictors of each set, no selection"
        fig = plot_added_value(summary[summary["model"] == model], model, f"{a.n_resamples} resamples, {selection}")
        fig.savefig(out_dir / f"added_value_{model}.png", dpi=110)
        plt.close(fig)
    cols = ["event", "model", "set", "TOE", "dTOE", "dTOE_low", "dTOE_high"]
    print("\n=== TOE and added value against the Phase-1 set (negative = better)\n")
    print(summary[cols].round(3).to_string(index=False))
    print(f"\nResults in {out_dir}")


if __name__ == "__main__":
    main()
