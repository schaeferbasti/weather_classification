# Extrem Weather Event Classification using Feature Selection

This repository contains the code of an pipeline and its components to classify extrem weather events using Feature Selection.

## Repository layout

Code, data and results are split by phase of the project plan [`docs/Planning.md`](docs/Planning.md) (the working copy; edit it there); code shared by several phases is in `src/common/`.
All commands run from the repository root (`python -m src.<phase>.<script>`).

| Folder | Content |
|---|---|
| `src/common/` | shared code: CERRA download/loading/collocation/labels (`cerra/`), classifiers, block CV + resampling + metrics (`binary_experiment.py`, `eval_utils.py`), day bootstrap (`bootstrap.py`), folder helpers (`paths.py`), Phase-0 `.mat` reader (`sokolov_meteo.py`) |
| `src/phase0/` | Sokolov et al. (2020) KNN reproduction |
| `src/phase1/` | CERRA rapid predictors, dataset build, experiment, station reference figure |
| `src/phase2/` | Tier-2 predictors (physics helpers, new columns), dataset build, block-by-block experiment |
| `data/phase<N>/` | datasets built by that phase (`data/legacy/`: old files from before the CERRA work, not used by the code) |
| `results/phase<N>/` | results of that phase |

## Reproducing the KNN part of Sokolov et al. (2020)

Python port of the KNN branch of `FindOptimalSequence_PlusSmooth_MyCV_20190501.m`
(Sokolov, Dmitriev, Gengembre & Delbarre, *JTECH* 37, 2020, doi:10.1175/JTECH-D-19-0120.1).
It reads the same `.mat` files as the MATLAB code
(`MeteoUSAClassified20130707_20140915_PlusFrontsPassage.mat`, and
`LidarData_InterpDatesUSA_20171208.mat` for the lidar preset).

```bash
# from the repository root
python -m src.phase0.run_pipeline --preset table4 --data-dir ~/Downloads/EventsFromLocalMeteo_2020_executable
python -m src.phase0.run_pipeline --preset table6        # METEO + 2-h means (paper Table 6/7)
python -m src.phase0.run_pipeline --preset matlab_out    # settings of the shipped MATLAB script (+ lidar EOFs)
python -m src.phase0.run_pipeline --preset table4 --method sokolov_fig2   # aggregation as drawn in paper Fig. 2
```

If `--data-dir` is omitted, `data/phase0/` and `~/Downloads/EventsFromLocalMeteo_2020_executable` are tried.
Results (log, selected sequence as CSV, Table 5/7-style intervals as JSON) go to `results/phase0/`.

| Module | What it mirrors |
|---|---|
| `src/common/sokolov_meteo.py` | predictor construction (U/V wind, `smooth(x,9,'moving')` 2-h means, lidar date filter + EOFs, event merging) |
| `src/common/eval_utils.py` | `fitcknn` (K=49, standardized, MATLAB tie rules), 10 contiguous time blocks CV, `recognition_error.m` (TOE), TCE/kappa, 100-resample evaluation |
| `src/phase0/feature_selection/sfs.py` | regularized greedy selection: per-step resampling of 1000 "others" + mode (MATLAB) or Fig. 2 sequence mode |

See `docs/sokolov_knn_port.md` for the list of differences between the earlier Python code and the MATLAB code, and for the validation against the paper.

## Phase 1: CERRA rapid predictors (breeze, fog, HWE)

Implements Planning Sections 1.2–1.3: 14 "rapid" predictors from CERRA for the labelled campaign
(July 2013 – September 2014), hourly labels and the same 10 chronological CV blocks as Phase 0.
Extra dependencies: `xarray netCDF4 pvlib cdsapi pyarrow matplotlib openpyxl`.

```bash
# 1. download (needs a CDS account, accepted CERRA licence and ~/.cdsapirc); restartable, ~193 requests
python -m src.common.cerra.download --dry-run                                   # list the requests
python -m src.common.cerra.download --start 2013-10-01 --end 2013-10-02        # quick test
python -m src.common.cerra.download                                             # full period
python -m src.common.cerra.download --phase 2                                   # Phase-2 fields, after phase 1

# 2. build the hourly dataset -> data/phase1/cerra_dataset/{dataset.parquet, cells_qc.csv, block_edges.csv, cells_map.png}
python -m src.phase1.build_dataset --phase0-data-dir ~/Downloads/Physics/Data/EventsFromLocalMeteo_2020

# while the download runs: only the complete months -> data/phase1/cerra_dataset_until_20131231/
python -m src.phase1.build_dataset --phase0-data-dir ~/Downloads/Physics/Data/EventsFromLocalMeteo_2020 --end 2013-12-31
```
The build stops with the list of incomplete months if a file is missing.

| Module | Content |
|---|---|
| `src/common/cerra/config.py` | period, fixed points x_c / x_L / x_S, land/sea thresholds, crop box |
| `src/common/cerra/download.py` | CDS requests (analysis + forecast leads), crop to 50–52°N, 1–4°E |
| `src/common/cerra/loading.py` | open cropped files, stack analysis/leads into hourly series |
| `src/common/cerra/collocation.py` | nearest pure land/sea cell, bilinear weights, grid rotation, QC table and map |
| `src/phase1/predictors.py` | the 14 predictors, `RAPID_SETS`, `DIRECT_SETS` (direct-fields comparison, to confirm) |
| `src/common/cerra/labels.py` | 15-min expert labels → hourly tolerant (±30 min), exact and majority targets |
| `notebooks/cerra_interpolation_tutorial.ipynb` | worked example of how grid values are moved to a point |

The label spreadsheet `matrice_cluster_usa_AS_PlusFronts.xlsx` has the same time stamps and labels as the Phase-0
`.mat` file (its rows are not chronological, so they are sorted). Ported from the notebook
`cerra_extended_rapid.ipynb` of the data-foundry repository, without the data-foundry wrappers (shuffling, IID splits).

### Phase-1 experiment (Planning steps 5–9)

```bash
python -m src.phase1.run_experiment                                               # breeze/fog/HWE x rapid/direct x 4 models
python -m src.phase1.run_experiment --models linear knn lightgbm                  # without Kumo (~4 min with 3 resamples)
python -m src.phase1.run_experiment --models kumo --fs-model linear               # Kumo; selection with a cheap model
```

For every event, predictor set (`rapid` = Planning Table P1, `direct` = downloaded fields only) and classifier
(`linear` logistic regression, `knn`, `lightgbm`, `kumo` = NVIDIA Kumo-Tabular):

* 10-fold chronological block CV with the Phase-0 blocks (column `block` of the dataset);
* inside each training fold: forward feature selection (inner leave-one-block-out CV, minimises TOE) and
  resampling of the "others" class (all event hours + `--others-ratio` x as many "others", default 1 = balanced),
  repeated `--n-resamples` times (default 20); imputation/scaling are fitted on the training rows only;
* the held-out block is predicted at its natural prevalence;
* reporting as Planning G.4: the probability is averaged over the resamples, so every hour counts once in the
  confusion matrix (printed as counts and row percentages); all measures come from that matrix. The range of TOE
  over single resamples only shows the effect of the random "others" draws, not the uncertainty from the few
  event days;
* output in `results/phase1/<timestamp>/`: `summary.csv` (TOE, TCE, kappa, TE/TA, OE/PA, CE/UA, matrix counts,
  TOE range over single resamples), `comparison_toe.csv` (rapid vs. direct), per-run JSON (confusion matrix,
  selected predictors per fold), out-of-fold probabilities and the decision-boundary plot of the two most often
  first-selected predictors (step 9, one boundary per fold).

### How good is CERRA? The reference figure

Two reference numbers per event and classifier. Only the input changes between the points:

* **sun only = baseline**: what time of day and season give without any weather;
* **weather station = benchmark**: the rapid predictors that the station measures;
* **CERRA**: the result, the closer to the station the better.

```bash
python -m src.phase1.run_station_benchmark                                    # sun and station; linear, KNN, LightGBM
python -m src.phase1.run_station_benchmark --models linear knn lightgbm kumo  # with Kumo (slow)
python -m src.phase1.run_station_benchmark --cerra-run results/phase1/<run>   # adds CERRA as the third point
python -m src.phase1.run_transfer_check                                       # station-trained model on 2 days of CERRA
```

With `--cerra-run` the references are recomputed on the hours, blocks and settings of that run. For a run with
fewer events or models pass the same `--events` / `--models`. On a short period the references move: with only
July-September 2013 the station (26 %) is hardly better than the sun (27 %) for breeze, so always read CERRA
against the references of the same period. The two-day check contains no events, so it only shows false alarms.

Code: `src/common/classifiers.py` (models), `src/common/binary_experiment.py` (CV, selection, resampling, metrics,
plot), `src/phase1/run_experiment.py` (command line). Kumo needs `torch` and NVIDIA's `sdm` (see `requirements.txt`); its
weights (~855 MB) are downloaded from Hugging Face on first use. Selection with Kumo itself is very slow, so pass
`--fs-model linear` or `--fs-model lightgbm` for Kumo runs.

## Phase 2: Tier-2 predictors, one block at a time

Implements Planning Section 6.1–6.3 with Appendices C–E and G.1: new predictors are added to the Phase-1 rapid set
**one block at a time**, so that the skill of each block can be seen on its own.

```bash
# 1. Phase-2 fields (112 requests -> data/phase2/; only after the Phase-1 download, never in parallel)
python -m src.common.cerra.download --phase 2

# 2. dataset = Phase-1 columns (same values) + new columns -> data/phase2/cerra_dataset/
python -m src.phase2.build_dataset --phase0-data-dir ~/Downloads/Physics/Data/EventsFromLocalMeteo_2020
#    before the Phase-2 download: only the columns computed from Phase-1 fields -> data/phase2/cerra_dataset_phase1_fields/
python -m src.phase2.build_dataset --phase0-data-dir ... --without-phase2-download
#    partial period as in Phase 1: --end 2013-12-31

# 3. experiment -> results/phase2/<timestamp>/
python -m src.phase2.run_experiment                                   # linear, KNN, LightGBM; all available blocks
python -m src.phase2.run_experiment --dataset data/phase2/cerra_dataset_phase1_fields/dataset.parquet
python -m src.phase2.run_experiment --models kumo --out-dir results/phase2/<date>_kumo   # Kumo, several hours

# 4. overview figure: sun, station, CERRA Phase 1 and Phase 2 for every classifier -> results/phase2/overview_all_models.png
python -m src.phase2.plot_overview --phase2-runs results/phase2/20261204_1200 results/phase2/<date>_kumo
```

New columns (`src/phase2/predictors.py`, formulas in `src/phase2/physics.py`):

| Event | Block | Columns | Needs |
|---|---|---|---|
| breeze | transition | `dUn10_1h`, `dT_LS_3h` | Phase-1 fields |
| breeze | pressure | `gradn_p` (cross-coast MSLP slope, 75 km plane fit) | Phase-1 fields |
| breeze | convergence | `conv10` (10-m convergence, 37.5 km fit) | Phase-1 fields |
| breeze | heating | `H_SW` (net solar energy since sunrise at x_L) | Phase-2 fields |
| breeze | stability | `LTS850` (θ850 − θ2m) | Phase-2 fields |
| breeze | skin | `dT_sk` (skin temperature land − sea) | Phase-2 fields |
| fog | history | `RH2m_max3h`, `DTd_min3h`, `V10_mean3h` (`DTd` = dewpoint depression) | Phase-1 fields |
| fog | shear | `dV100_10` | Phase-1 fields |
| fog | cooling / rain | `C_LW3h` (3-h long-wave loss), `R6h` (6-h precipitation) | Phase-2 fields |
| fog | moisture / air-sea | `q925`, `T2mL_TskS` | Phase-2 fields |
| HWE | persistence | `dp_6h`, `G10_max3h`, `V925_mean3h` | Phase-1 fields |
| HWE | mixing | `dV925_10`, `LTS925` | Phase-1 fields |
| HWE | synoptic | `gradp_syn` (150 km fit), `Vg` (geostrophic wind) | Phase-1 fields |
| HWE | vorticity | `zeta850` (75 km fit, earth-relative winds) | Phase-2 fields |

Temporal features use only the current and earlier hours (NaN across gaps). Accumulated fields are collocated,
then de-accumulated per forecast lead; the build prints the number of negative precipitation increments as the
time-handling check of Appendix C.2.

Experiment design (`src/phase2/run_experiment.py`): per event and classifier, `base` (rapid set), `+<block>` for every
block whose columns are in the dataset, and `all`. Same CV blocks, resampling and G.4 reporting as Phase 1, the same
seed for every set (so the runs are paired hour by hour), and **no feature selection** by default (`--fs none`):
with selection, even a useless column changes the result a little, because it changes the greedy search path.
Added value = TOE(+block) − TOE(base) with a 95 % interval from a paired bootstrap over days
(`src/common/bootstrap.py`); a block counts as helpful only if the whole interval is below zero. Output:
`summary.csv` and `added_value_<model>.png`.

