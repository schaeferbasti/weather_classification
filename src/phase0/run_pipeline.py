"""
Reproduction of the KNN experiments of Sokolov et al. (2020), "Automated Classification of
Regional Meteorological Events in a Coastal Area Using In Situ Measurements", JTECH 37,
doi:10.1175/JTECH-D-19-0120.1 - ported from FindOptimalSequence_PlusSmooth_MyCV_20190501.m.

Run from the repository root, e.g.

    python -m src.phase0.run_pipeline --preset table4 --data-dir ~/Downloads/EventsFromLocalMeteo_2020_executable
    python -m src.phase0.run_pipeline --preset table6
    python -m src.phase0.run_pipeline --preset matlab_out     # same settings as the MATLAB .out run

Presets
    table4      METEO experiment (paper Table 4 / Table 5): 13 basic predictors
    table6      METEO+Avg2h experiment (paper Table 6 / Table 7): + 9 two-hour means
    matlab_out  settings of the MATLAB script as shipped (Avg2h + lidar EOFs, 5 resamples,
                stop on increasing error) -> compare with the MATLAB *.out file
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.sokolov_meteo import CLASS_NAMES, METEO_MAT, load_meteo_dataset
from src.phase0.feature_selection.fs_utils import select_features
from src.common.eval_utils import evaluate_feature_set

from src.common.paths import data_dir, results_dir

DEFAULT_DATA_DIRS = [data_dir(0), Path.home() / "Downloads" / "EventsFromLocalMeteo_2020_executable"]

PRESETS = {
    # Table 4: no 2h means, no lidar, all dates; 49 resamples; 10 steps listed even though
    # the error goes up again after step 5 -> StopOnDecreasingAccuracy = false
    "table4": dict(use_avg_data=False, use_lidar_data=False, filter_by_lidar_dates=False,
                   n_resamples=49, stop_on_increase=False, max_steps=10),
    "table6": dict(use_avg_data=True, use_lidar_data=False, filter_by_lidar_dates=False,
                   n_resamples=49, stop_on_increase=False, max_steps=10),
    "matlab_out": dict(use_avg_data=True, use_lidar_data=True, filter_by_lidar_dates=True,
                       n_resamples=5, stop_on_increase=True, max_steps=10),
}


def possible_set_length(errors: list[float]) -> int:
    """'Possible' set (P): features up to the last one for which the error keeps decreasing."""
    n = 1
    while n < len(errors) and errors[n] < errors[n - 1]:
        n += 1
    return n


def optimal_set_length(errors: list[float], p_len: int, toe_high: float) -> int:
    """'Optimal' set (O): shortest prefix whose TOE lies inside the TOE interval of P."""
    for n in range(1, p_len + 1):
        if errors[n - 1] <= toe_high:
            return n
    return p_len


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=PRESETS, default="table4")
    ap.add_argument("--data-dir", default=None,
                    help="folder with the MATLAB .mat files (Meteo + Lidar); default: first of "
                         + ", ".join(str(d) for d in DEFAULT_DATA_DIRS) + " that contains them")
    ap.add_argument("--out-dir", default=str(results_dir(0)))
    ap.add_argument("--method", choices=["sokolov", "sokolov_fig2"], default="sokolov",
                    help="sokolov = MATLAB per-step mode (default); sokolov_fig2 = paper Fig. 2 sequence mode")
    ap.add_argument("--type-of-event", default="Breeze Fog Storm")
    ap.add_argument("--n-others", type=int, default=1000, help="retained 'others' samples; -1 = all")
    ap.add_argument("--n-resamples", type=int)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--stop-on-increase", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--n-neighbors", type=int, default=49)
    ap.add_argument("--n-folds", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--eval-resamples", type=int, default=100, help="resamples for Table 5/7 intervals; 0 = skip")
    args = ap.parse_args()

    cfg = dict(PRESETS[args.preset])
    for key in ("n_resamples", "max_steps", "stop_on_increase"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    n_others = None if args.n_others < 0 else args.n_others

    if args.data_dir is None:
        found = [d for d in DEFAULT_DATA_DIRS if (d / METEO_MAT).exists()]
        if not found:
            raise SystemExit(f"{METEO_MAT} not found - pass --data-dir <folder of the MATLAB repo>")
        args.data_dir = found[0]
    X, y = load_meteo_dataset(
        Path(args.data_dir).expanduser(),
        use_avg_data=cfg["use_avg_data"], use_lidar_data=cfg["use_lidar_data"],
        filter_by_lidar_dates=cfg["filter_by_lidar_dates"], type_of_event=args.type_of_event,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = (f"KNN_{args.preset}_{args.method}_K{args.n_neighbors}_KFold{args.n_folds}_NOthers{n_others}"
            f"x{cfg['n_resamples']}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M}")
    log_file = open(out_dir / f"{stem}.log", "w")

    def log(msg: str):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"Preset {args.preset}: {cfg}, n_others={n_others}, method={args.method}, K={args.n_neighbors}, "
        f"folds={args.n_folds}, seed={args.seed}")
    counts = y.value_counts().sort_index()
    log("Samples per class: " + ", ".join(f"{CLASS_NAMES.get(c, c)}={n}" for c, n in counts.items()))
    log("Predictors: " + ", ".join(f"{i + 1}:{c}" for i, c in enumerate(X.columns)))

    t0 = time.time()
    res = select_features(
        args.method, X, y, max_features=cfg["max_steps"], random_state=args.seed,
        n_others=n_others, n_resamples=cfg["n_resamples"], stop_on_increase=cfg["stop_on_increase"],
        n_folds=args.n_folds, n_neighbors=args.n_neighbors, n_jobs=args.n_jobs, log=log,
    )
    summary = res.summary
    log(f"\nSelected sequence ({time.time() - t0:.0f} s):\n{summary.to_string(index=False)}")
    summary.to_csv(out_dir / f"{stem}_sequence.csv", index=False)

    if args.eval_resamples > 0 and len(summary):
        feats = summary["feature"].tolist()
        errs = summary["error"].tolist()
        evals = {}
        p_len = possible_set_length(errs)
        evals["P"] = feats[:p_len]
        ev_p = evaluate_feature_set(X, y, evals["P"], n_others=n_others, n_resamples=args.eval_resamples,
                                    n_folds=args.n_folds, n_neighbors=args.n_neighbors,
                                    random_state=args.seed + 1, n_jobs=args.n_jobs)
        o_len = optimal_set_length(errs, p_len, ev_p["summary"].loc["TOE", "high"])
        evals["O"] = feats[:o_len]
        evals["first two"] = feats[:2]
        results = {"P": ev_p}
        for key in ("O", "first two"):
            results[key] = ev_p if evals[key] == evals["P"] else evaluate_feature_set(
                X, y, evals[key], n_others=n_others, n_resamples=args.eval_resamples, n_folds=args.n_folds,
                n_neighbors=args.n_neighbors, random_state=args.seed + 1, n_jobs=args.n_jobs)
        export = {}
        for key, ev in results.items():
            names = [CLASS_NAMES.get(c, c) for c in ev["labels"]]
            log(f"\n=== {key} set: {ev['features']} ({args.eval_resamples} resamples) ===")
            log(ev["summary"].round(3).to_string())
            log("Confusion matrix summed over resamples (rows=true, cols=predicted):")
            log(pd.DataFrame(ev["cm"], index=names, columns=names).to_string())
            log("PA: " + ", ".join(f"{n}={1 - oe:.1%}" for n, oe in zip(names, ev["pooled"]["OE"])))
            log("UA: " + ", ".join(f"{n}={1 - ce:.1%}" for n, ce in zip(names, ev["pooled"]["CE"])))
            export[key] = {"features": ev["features"], **ev["summary"].round(4).to_dict(orient="index")}
        (out_dir / f"{stem}_evaluation.json").write_text(json.dumps(export, indent=2))

    log_file.close()
    print(f"\nResults written to {out_dir / stem}*")


if __name__ == "__main__":
    np.set_printoptions(linewidth=150)
    main()
