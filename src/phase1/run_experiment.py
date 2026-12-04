"""Phase-1 CERRA feasibility experiment (Planning.md Section 1.3, steps 5-9).

For every event (breeze, fog, HWE), predictor set (rapid / direct) and classifier (linear, knn, lightgbm,
kumo): forward feature selection and "others" resampling inside each training fold, 10-fold chronological
block CV with the Phase-0 blocks, paper-compatible measures and a decision-boundary plot.

Run from the repository root after ``python -m src.phase1.build_dataset``:

    python -m src.phase1.run_experiment                                         # everything with the defaults
    python -m src.phase1.run_experiment --events hwe --models linear lightgbm   # a subset
    python -m src.phase1.run_experiment --models kumo --fs-model lightgbm       # Kumo with a cheaper selector

Outputs in ``results/phase1/<timestamp>/``:
    summary.csv                       one row per (event, set, model): TOE/TCE/kappa/TE/PA/UA ... of the
                                      pooled matrix (each hour once), range over single resamples, matrix
    comparison_toe.csv                TOE table: rows = event/model, columns = predictor set (step 7)
    <event>_<set>_<model>.json        full result: confusion matrix (counts, row %), per-fold selections, settings
    <event>_<set>_<model>_oof.parquet out-of-fold mean P(event) per hour
    <event>_<set>_<model>_boundary.png decision boundaries of the two most informative predictors (step 9)
    run.log                           console output
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.phase1.predictors import DIRECT_SETS, RAPID_SETS
from src.common.classifiers import DEFAULT_PARAMS, MODEL_NAMES
from src.common.binary_experiment import format_confusion, plot_decision_boundaries, run_experiment

from src.common.paths import data_dir, results_dir
PREDICTOR_SETS = {"rapid": RAPID_SETS, "direct": DIRECT_SETS}
LABEL_SUFFIX = {"tolerant": "", "exact": "_exact", "majority": "_majority"}
SUMMARY_STATS = ["TOE", "TCE", "kappa", "TE", "TA", "OE_event", "PA_event", "UA_event", "OE_other", "PA_other",
                 "UA_other"]


class Tee:
    """Write console output to the terminal and to run.log."""

    def __init__(self, path: Path):
        self.file, self.stdout = open(path, "w"), sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def to_json(obj):
    if isinstance(obj, dict):
        return {str(k): to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, default=data_dir(1) / "cerra_dataset" / "dataset.parquet")
    p.add_argument("--events", nargs="+", default=["breeze", "fog", "hwe"], choices=["breeze", "fog", "hwe"])
    p.add_argument("--sets", nargs="+", default=["rapid", "direct"], choices=list(PREDICTOR_SETS))
    p.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=list(MODEL_NAMES))
    p.add_argument("--label", default="tolerant", choices=list(LABEL_SUFFIX),
                   help="hourly label variant (Appendix G.2); tolerant = any positive within +-30 min")
    p.add_argument("--n-resamples", type=int, default=20, help="draws of the 'others' class per training fold")
    p.add_argument("--others-ratio", type=float, default=1.0,
                   help="'others' drawn per event row in the training fold (1 = balanced)")
    p.add_argument("--n-others", type=int, default=None, help="fixed number of 'others' instead of --others-ratio")
    p.add_argument("--fs", default="forward", choices=["forward", "none"],
                   help="forward: use the in-fold selected subset; none: use all predictors of the set")
    p.add_argument("--fs-model", default=None, choices=list(MODEL_NAMES),
                   help="classifier inside the feature selection (default: the evaluated classifier)")
    p.add_argument("--threshold", type=float, default=0.5, help="P(event) threshold")
    p.add_argument("--knn-k", type=int, default=DEFAULT_PARAMS["knn"]["n_neighbors"])
    p.add_argument("--kumo-size", default=DEFAULT_PARAMS["kumo"]["size"], choices=["small", "medium", "large"])
    p.add_argument("--kumo-estimators", type=int, default=DEFAULT_PARAMS["kumo"]["num_estimators"])
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=None)
    a = p.parse_args()

    out_dir = a.out_dir or results_dir(1) / datetime.now().strftime("%Y%m%d_%H%M")
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(out_dir / "run.log")
    print(f"Phase-1 experiment, {datetime.now():%Y-%m-%d %H:%M}\nSettings: {vars(a)}\n")

    df = pd.read_parquet(a.dataset).sort_values("valid_time").reset_index(drop=True)
    print(f"{len(df)} hours, {df['valid_time'].min()} .. {df['valid_time'].max()}, blocks {sorted(df['block'].unique())}")
    params = {"linear": None, "knn": {"n_neighbors": a.knn_k}, "lightgbm": None,
              "kumo": {"size": a.kumo_size, "num_estimators": a.kumo_estimators}}

    rows = []
    for event in a.events:
        target = f"y_{event}{LABEL_SUFFIX[a.label]}"
        print(f"\n=== {event}: target {target}, {int(df[target].sum())} event hours "
              f"({100 * df[target].mean():.2f} %)")
        for set_name in a.sets:
            features = PREDICTOR_SETS[set_name][event]
            for model in a.models:
                print(f"\n--- {event} / {set_name} {features} / {model}", flush=True)
                res = run_experiment(df, target, features, model, params[model], n_resamples=a.n_resamples,
                                     others_ratio=None if a.n_others else a.others_ratio, n_others=a.n_others,
                                     feature_selection=a.fs, fs_model=a.fs_model, threshold=a.threshold,
                                     seed=a.seed)
                stem = f"{event}_{set_name}_{model}"
                res["oof"].to_parquet(out_dir / f"{stem}_oof.parquet", index=False)
                (out_dir / f"{stem}.json").write_text(json.dumps(
                    to_json({k: v for k, v in res.items() if k != "oof"} | {"event": event, "set": set_name}),
                    indent=2))
                print("    confusion matrix, every hour once (rows true, columns predicted):\n"
                      + format_confusion(res["cm"]))
                (tn, fp), (fn, tp) = res["cm"]
                row = {"event": event, "set": set_name, "model": model, "n_hours": res["n_rows"],
                       "n_events": res["n_events"], "boundary_pair": " + ".join(res["boundary_pair"]),
                       "runtime_s": round(res["runtime_s"])}
                row |= {stat: res["bagged"][stat] for stat in SUMMARY_STATS}
                row |= {"TOE_resamples_low": res["resample_spread"]["TOE"]["low"],
                        "TOE_resamples_high": res["resample_spread"]["TOE"]["high"],
                        "true_other_pred_other": tn, "true_other_pred_event": fp,
                        "true_event_pred_other": fn, "true_event_pred_event": tp}
                rows.append(row)
                pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)  # saved after every run

                if not a.no_plots:
                    import matplotlib
                    matplotlib.use("Agg")
                    import matplotlib.pyplot as plt

                    ax = plot_decision_boundaries(df, res, title=f"{event} / {set_name} set", seed=a.seed)
                    ax.figure.savefig(out_dir / f"{stem}_boundary.png", dpi=150, bbox_inches="tight")
                    plt.close(ax.figure)

    summary = pd.DataFrame(rows)
    comparison = summary.pivot_table(index=["event", "model"], columns="set", values="TOE")
    comparison.to_csv(out_dir / "comparison_toe.csv")
    print("\n=== TOE (every hour once): rapid vs. direct predictor sets\n")
    print(comparison.round(3).to_string())
    print(f"\nResults in {out_dir}")


if __name__ == "__main__":
    main()
