"""Build the Phase-2 hourly dataset: the Phase-1 columns plus the Tier-2 predictors (src/phase2/predictors.py).

Same hours, labels and CV blocks as Phase 1; the Phase-1 columns are computed by the same code, so they are
identical. Run from the repository root:

    # both downloads complete
    python -m src.phase2.build_dataset --phase0-data-dir ~/Downloads/Physics/Data/EventsFromLocalMeteo_2020

    # only the Phase-1 download: the predictors that need no new fields (group A)
    python -m src.phase2.build_dataset --phase0-data-dir ... --without-phase2-download

    # while the download runs: only complete months (as in Phase 1)
    python -m src.phase2.build_dataset --phase0-data-dir ... --end 2013-12-31

Outputs in ``data/phase2/<name>/`` with name ``cerra_dataset``, ``cerra_dataset_until_<end>`` and the suffix
``_phase1_fields`` without the Phase-2 download: dataset.parquet, cells_qc.csv, cells_map.png, block_edges.csv,
dataset_meta.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.common.cerra.collocation import select_cells
from src.common.cerra.config import DEFAULT_LABEL_FILE, DEFAULT_LOCAL_DIR, DEFAULT_PHASE2_DIR, DOWNLOAD_END, STATION
from src.common.cerra.download import PHASE2_REQUESTS
from src.common.cerra.loading import load_all, load_phase2
from src.common.paths import data_dir
from src.phase1.build_dataset import check_files, labelled_rows, print_summary, save_cells
from src.phase1.predictors import FEATURE_COLUMNS, QC_COLUMNS, build_predictors
from src.phase2.predictors import FROM_PHASE1_FIELDS, FROM_PHASE2_FIELDS, RADII_KM, from_phase1_fields, from_phase2_fields


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cerra-dir", type=Path, default=DEFAULT_LOCAL_DIR, help="cropped Phase-1 CERRA files")
    p.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR,
                   help="cropped Phase-2 CERRA files (download.py --phase 2)")
    p.add_argument("--without-phase2-download", action="store_true",
                   help="only the predictors computed from the Phase-1 download")
    p.add_argument("--label-file", type=Path, default=DEFAULT_LABEL_FILE)
    p.add_argument("--phase0-data-dir", type=Path, default=None,
                   help="folder with the Phase-0 .mat file, to reuse exactly the same CV blocks")
    p.add_argument("--n-folds", type=int, default=10)
    p.add_argument("--end", default=DOWNLOAD_END, help="last day to use (default: the whole campaign)")
    p.add_argument("--out-dir", type=Path, default=None)
    a = p.parse_args()

    end = pd.Timestamp(a.end)
    if end > pd.Timestamp(DOWNLOAD_END):
        raise SystemExit(f"--end must not be after {DOWNLOAD_END}")
    with_phase2 = not a.without_phase2_download
    name = "cerra_dataset" + (f"_until_{end:%Y%m%d}" if end < pd.Timestamp(DOWNLOAD_END) else "")
    name += "" if with_phase2 else "_phase1_fields"
    out_dir = (a.out_dir or data_dir(2) / name).expanduser()
    cerra_dir, phase2_dir = a.cerra_dir.expanduser(), a.phase2_dir.expanduser()
    check_files(cerra_dir, f"{end:%Y-%m-%d}")
    if with_phase2:
        check_files(phase2_dir, f"{end:%Y-%m-%d}", PHASE2_REQUESTS, invariant=False)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_all(cerra_dir, half_window=None)  # the whole cropped area, for the spatial fits
    selections = select_cells(data["invariant"])
    save_cells(data, selections, out_dir)
    base = build_predictors(data, selections)
    parts = [base[FEATURE_COLUMNS + QC_COLUMNS], from_phase1_fields(base, data)]
    new_columns = list(FROM_PHASE1_FIELDS)
    if with_phase2:
        phase2 = load_phase2(phase2_dir, data["invariant"], data["window"])
        parts.append(from_phase2_fields(base, data, phase2, selections))
        new_columns += FROM_PHASE2_FIELDS
    features = pd.concat(parts, axis=1)
    features = features[features.index < end + pd.Timedelta(days=1)]  # files of later months may already exist

    df = labelled_rows(features, a.label_file.expanduser(), a.phase0_data_dir and a.phase0_data_dir.expanduser(),
                       a.n_folds, out_dir)
    df.to_parquet(out_dir / "dataset.parquet", index=False)
    meta = {
        "station": STATION,
        "phase1_columns": FEATURE_COLUMNS,
        "phase2_columns": new_columns,
        "with_phase2_download": with_phase2,
        "radii_km": RADII_KM,
        "cerra_dir": str(cerra_dir),
        "phase2_dir": str(phase2_dir) if with_phase2 else None,
        "label_file": str(a.label_file),
        "end": f"{end:%Y-%m-%d}",
        "n_rows": len(df),
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2))
    print_summary(df, FEATURE_COLUMNS + new_columns, out_dir)


if __name__ == "__main__":
    main()
