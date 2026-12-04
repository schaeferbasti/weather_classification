"""Build the Phase-1 hourly CERRA dataset (Planning.md Sections 1.2-1.3) from the downloaded files.

Steps: load the cropped CERRA files -> choose land/sea/bilinear cells -> 14 rapid predictors ->
hourly expert labels (tolerant / exact / majority) -> 10 chronological CV blocks (the Phase-0 blocks).

Run from the repository root after ``python -m src.common.cerra.download``:

    python -m src.phase1.build_dataset --phase0-data-dir ~/Downloads/Physics/Data/EventsFromLocalMeteo_2020

Outputs in ``--out-dir`` (default ``data/phase1/cerra_dataset``):
    dataset.parquet    one row per labelled hour, chronological: valid_time, block, predictors, QC, labels
    cells_qc.csv       selected grid cells, land fractions, orography, weights (Planning.md Section 1.3 step 1)
    block_edges.csv    start/end of the 10 CV blocks
    cells_map.png      map of the selected cells

The build stops if a monthly file is missing. To look at the first months while the download is still running,
build only up to the last complete month, e.g. ``--end 2013-12-31``; the output then goes to
``data/phase1/cerra_dataset_until_20131231`` so it cannot be mixed up with the full dataset.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.common.cerra.collocation import plot_selections, select_cells, selection_table
from src.common.cerra.config import (
    COAST_POINT,
    DEFAULT_LABEL_FILE,
    DEFAULT_LOCAL_DIR,
    DOWNLOAD_END,
    DOWNLOAD_START,
    LAND_POINT,
    SEA_POINT,
    STATION,
)
from src.common.cerra.download import REQUESTS, monthly_requests
from src.common.cerra.labels import hourly_labels, load_expert_labels
from src.common.cerra.loading import load_all
from src.phase1.predictors import DIRECT_SETS, FEATURE_COLUMNS, QC_COLUMNS, RAPID_SETS, build_predictors
from src.common.eval_utils import assign_time_blocks, time_block_edges

from src.common.paths import data_dir


def phase0_block_edges(phase0_data_dir: Path | None, labels_15min: pd.DataFrame, n_folds: int) -> pd.DataFrame:
    """Blocks of the Phase-0 run (the .mat rows after NaN removal) if available, else of the label timeline."""
    if phase0_data_dir is not None:
        from src.common.sokolov_meteo import load_meteo_dataset

        X, _ = load_meteo_dataset(phase0_data_dir)
        print(f"CV blocks from the Phase-0 data ({len(X)} rows)")
        return time_block_edges(X.index, n_folds)
    print(f"Warning: no --phase0-data-dir, CV blocks from the {len(labels_15min)} label rows. "
          "They can differ by a few rows from the Phase-0 blocks.")
    return time_block_edges(labels_15min.index, n_folds)


def check_files(cerra_dir: Path, end: str, requests: dict = REQUESTS, invariant: bool = True) -> None:
    """Stop with a clear message if any file needed for DOWNLOAD_START .. end is missing."""
    needed = ["invariant.nc"] if invariant else []
    needed += [name for _, _, name in monthly_requests(DOWNLOAD_START, end, requests)]
    missing = [name for name in needed if not (cerra_dir / name).exists()]
    if missing:
        months = sorted({name.rsplit("_", 1)[-1][:6] for name in missing if name != "invariant.nc"})
        raise SystemExit(
            f"{len(missing)} of {len(needed)} files missing in {cerra_dir}, e.g. {missing[:3]}.\n"
            f"Incomplete months: {', '.join(months) or 'none (invariant.nc)'}. Wait for the download, or build "
            "only up to the last complete month with --end YYYY-MM-DD.")
    print(f"All {len(needed)} files for {DOWNLOAD_START} .. {end} present")


def save_cells(data: dict, selections: dict, out_dir: Path) -> None:
    """cells_qc.csv and cells_map.png: which grid cells feed which predictor (Planning 1.3 step 1)."""
    qc = selection_table(data["invariant"], selections, data["grid_offset"])
    qc.to_csv(out_dir / "cells_qc.csv", index=False)
    print(qc.round(3).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ax = plot_selections(data["invariant"], selections)
    ax.figure.savefig(out_dir / "cells_map.png", dpi=150, bbox_inches="tight")
    plt.close(ax.figure)


def labelled_rows(features: pd.DataFrame, label_file: Path, phase0_data_dir: Path | None, n_folds: int,
                  out_dir: Path) -> pd.DataFrame:
    """Keep the labelled hours, add the hourly labels and the Phase-0 CV block; valid_time becomes a column."""
    labels_15min = load_expert_labels(label_file)
    labels = hourly_labels(labels_15min, features.index)
    edges = phase0_block_edges(phase0_data_dir, labels_15min, n_folds)
    edges.to_csv(out_dir / "block_edges.csv", index=False)
    df = features.loc[labels.index].join(labels)
    df.insert(0, "block", assign_time_blocks(df.index, edges))
    return df.reset_index()  # keep valid_time as a column, rows stay in chronological order


def print_summary(df: pd.DataFrame, feature_columns: list[str], out_dir: Path) -> None:
    y_cols = [c for c in df.columns if c.startswith("y_")]
    print(f"\n{len(df)} labelled hours, {df['valid_time'].min()} .. {df['valid_time'].max()}")
    print("Missing values per predictor:")
    print(df[feature_columns].isna().sum().loc[lambda s: s > 0].to_string())
    print("Positive hours per target:")
    print(df[y_cols].sum().to_string())
    print(f"Written to {out_dir}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cerra-dir", type=Path, default=DEFAULT_LOCAL_DIR, help="cropped CERRA files")
    p.add_argument("--label-file", type=Path, default=DEFAULT_LABEL_FILE)
    p.add_argument("--phase0-data-dir", type=Path, default=None,
                   help="folder with the Phase-0 .mat file, to reuse exactly the same CV blocks")
    p.add_argument("--n-folds", type=int, default=10)
    p.add_argument("--end", default=DOWNLOAD_END, help="last day to use (default: the whole campaign)")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="default data/phase1/cerra_dataset, or ..._until_<end> with --end")
    a = p.parse_args()
    end = pd.Timestamp(a.end)
    if end > pd.Timestamp(DOWNLOAD_END):
        raise SystemExit(f"--end must not be after {DOWNLOAD_END}")
    partial = end < pd.Timestamp(DOWNLOAD_END)
    default_name = f"cerra_dataset_until_{end:%Y%m%d}" if partial else "cerra_dataset"
    out_dir = (a.out_dir or data_dir(1) / default_name).expanduser()
    check_files(a.cerra_dir.expanduser(), f"{end:%Y-%m-%d}")
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_all(a.cerra_dir.expanduser())
    selections = select_cells(data["invariant"])
    save_cells(data, selections, out_dir)

    features = build_predictors(data, selections)
    features = features[features.index < end + pd.Timedelta(days=1)]  # files of later months may already exist
    df = labelled_rows(features[FEATURE_COLUMNS + QC_COLUMNS], a.label_file.expanduser(),
                       a.phase0_data_dir and a.phase0_data_dir.expanduser(), a.n_folds, out_dir)
    df.to_parquet(out_dir / "dataset.parquet", index=False)

    meta = {
        "points": {"station": STATION, "coast": COAST_POINT, "land": LAND_POINT, "sea": SEA_POINT},
        "rapid_sets": RAPID_SETS,
        "direct_sets": DIRECT_SETS,
        "label_file": str(a.label_file),
        "cerra_dir": str(a.cerra_dir),
        "end": f"{end:%Y-%m-%d}",
        "n_rows": len(df),
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2))

    print_summary(df, FEATURE_COLUMNS, out_dir)


if __name__ == "__main__":
    main()
