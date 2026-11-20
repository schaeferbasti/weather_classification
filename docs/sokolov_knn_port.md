# KNN part of Sokolov et al. (2020): MATLAB vs. earlier Python code

Reference: `FindOptimalSequence_PlusSmooth_MyCV_20190501.m` + `recognition_error.m`
(MATLAB repo `EventsFromLocalMeteo_2020_executable`) and Sokolov et al., *JTECH* 37 (2020) 723–739.
"Before" = the earlier `run_pipeline.py` / `sfs.py` / `eval_utils.py` of this repo.

## Differences found

### Critical (each one alone prevents reproducing the paper)

| # | Topic | MATLAB / paper | Python before | Now |
|---|---|---|---|---|
| 1 | **Optimisation direction** | maximises accuracy = 1 − TOE | `evaluate_other_proxy_model` returns the TOE (an *error*) but `sfs` keeps the feature with the **highest** score → the **worst** feature is added at every step (that is why `Rain` ranked first) | minimises TOE |
| 2 | **Cross-validation** | 10 *contiguous blocks in time order*, no shuffling (`MyCrossValWithoutTimeCorrelations`); every sample is predicted once and TOE is computed on all out-of-fold predictions | one random stratified 67/33 hold-out (`generate_train_test_split`) → neighbouring 15-min samples end up in train *and* validation (the paper explicitly rejects this) | block 10-fold |
| 3 | **Feature scaling** | `fitcknn(...,'StandardizeData',1,'Distance','sEuclidean')` → z-scores with the training-fold mean/std | none: `KNeighborsClassifier` on raw units, distance dominated by `Bar`/`Pres` (~10³), `SolarRad` (0–900), `hf` | z-scored per fold |
| 4 | **Regularisation by resampling "others"** | at **every** step i the 1000 "others" are re-drawn `N_resample_others` times (paper: 49; shipped script: 5); best feature per resample; the step's feature = **mode** (ties → lowest column index); its error = mean TOE of the resamples that chose it | 10 independent full SFS runs on 10 fixed parquet sets, then features ranked by the mean of their stored score regardless of the step they were picked in | per-step resampling + mode |
| 5 | **Candidate features** | `HorWind, DirWind, UWind, VWind, Pres, Rain, SolarRad, T, Hum, Ustar, SigZ, HF, MF` (13, paper Table 1) [+ 9 two-hour means for Table 6] | `Dates, hour UTC, zsig, ustar, mf, hf, w, vel, dir, T, Hum, DewPt, Bar, Rain, SolarRad`: **UWind/VWind missing**, extra `w` (vertical wind), `DewPt`, and `Dates`/`hour UTC` (time stamps as predictors – leakage-prone, events cluster in time) | MATLAB list, same order |
| 6 | **Data rows** | full chronological series (42 431 samples, 15 min), resampled inside the algorithm | `matrice_cluster_*.parquet`: 10 fixed subsets, each 1000 others + all events, **rows shuffled** (so even a block CV on them would not be in time order) | loads the `.mat` |

### Smaller differences

| # | Topic | MATLAB / paper | Python before | Now |
|---|---|---|---|---|
| 7 | 2-h moving averages | `smooth(x,9,'moving')` on the complete series (window shrinks 1,3,5,7 at the ends, NaNs ignored); `DirWind2h = atan2(U2h,V2h)·180/π + 180` | not present | ported (`--preset table6`) |
| 8 | Preprocessing | none | AutoGluon `AutoMLPipelineFeatureGenerator` (type inference, datetime expansion, categorical handling, may drop features) | none |
| 9 | Stopping | stop when the error increases (`StopOnDecreasingAccuracy`) or at `ExitAtStep = 10`. Paper Tables 4/6 list 10 steps although the error rises again → they were run **without** stopping | always 10 features; "trivial case" returns all features with NaN | `--stop-on-increase/--no-stop-on-increase`, presets set it |
| 10 | Neighbour ties | `IncludeTies=false`: among equidistant neighbours the lowest index (earliest sample) wins; `BreakTies='smallest'` for vote ties | sklearn picks equidistant neighbours arbitrarily (≈1 % of predictions differ with a single discrete feature such as `Hum`, ~0 with ≥2 features) | MATLAB rules |
| 11 | Size of the "others" subset | stratified `cvpartition` hold-out → 999–1001 samples | exactly 1000 (pre-made) | exactly 1000, redrawn |
| 12 | Event classes | code 4 (front passage) merged into "others"; 184 HWE | parquet has 185 "Strom": one sample that is a front passage in the `.mat` is labelled storm | `.mat` labels |
| 13 | Time stamps | `vecDateTimeUSA` | parquet `Dates` (+`hour UTC`) are shifted by **+1 day** w.r.t. the `.mat` (exact −24 h match on 2828 rows) – harmless unless `Dates` is a feature, but points to a datenum conversion off-by-one | `.mat` time stamps |
| 14 | Returned value | — | `values` documented as "marginal gain" but it is the absolute score; `prev_score` unused; `recall_score` result overwritten; `predict` called twice | cleaned up |
| 15 | Evaluation stage (Tables 5/7, Figs 4/7) | 100 resamples of the others class → TOE, TCE, κ with intervals, summed confusion matrix | missing | `evaluate_feature_set` (+ automatic P/O sets) |
| 16 | Random numbers | unseeded MATLAB RNG | `random_state=i` | `--seed`; individual draws can never match MATLAB exactly |

What was already equivalent: K = 49, uniform weights, TOE = mean per-class omission error with a uniform prior (`calc_total_omission_error` ≡ `recognition_error.m`), first-index tie-breaking between equally good features.

### Things in the MATLAB code itself worth knowing

* The shipped script is configured for **Avg2h + lidar EOFs + lidar-date filtering + 5 resamples + stop on increase** – *not* the configuration of paper Table 4 (no 2-h means, no lidar, all dates, 49 resamples, no stopping). The `KNN_DATA_Usa_Avg2h_Lidar_...out` file comes from that configuration (`--preset matlab_out`).
* `predictors_all`/`response_all` are stored (l. 256) *before* NaN rows are removed (l. 390), so with `N_retained_others ≠ inf` the NaN removal is effectively bypassed. Only 4 rows (all "others") contain NaN; the port simply drops them.
* Paper Fig. 2 describes a different aggregation than the code: one complete greedy sequence per resample, then the most probable sequence is found level by level. The code instead takes the mode at every step. Both are implemented (`--method sokolov` = code, `--method sokolov_fig2` = figure).
* Kappa in paper Table 2 is written in a class-averaged form, but the numbers in Table 5 / Fig. 4 are reproduced by the ordinary Cohen's κ of the count confusion matrix (Fig. 4 KNN matrix → κ = 0.569, Table 5: 0.571; Fig. 7 KNN matrix → TOE/TCE/κ = 0.163/0.165/0.731, Table 7: 0.163/0.166/0.730); commission errors are column-normalised.
* How the paper's confidence intervals were computed is not stated; the port reports the 2.5/97.5 % percentiles over the 100 resamples (plus mean and median).

## Validation

Runs of the port (seed 0, logs in `results/`). Remaining differences come from the random
draws of the "others" class, which cannot be replayed from MATLAB.

**Paper Table 4 (METEO, `--preset table4`, 49 resamples, ~4 min on 2 cores)**

| step | paper | error | port | error |
|---|---|---|---|---|
| 1 | HorWind | 0.362 | HorWind | 0.361 |
| 2 | Hum | 0.231 | Hum | 0.231 |
| 3 | DirWind (O) | 0.164 | DirWind (O) | 0.166 |
| 4 | SolarRad | 0.160 | SolarRad | 0.160 |
| 5 | SigW (P) | 0.159 | SigZ (P) | 0.158 |
| 6 | Rain | 0.160 | Rain | 0.161 |
| 7 | T | 0.163 | MF (19 votes vs. T 18) | 0.164 |
| 8 | HF | 0.161 | T | 0.171 |
| 9 | Pres | 0.169 | Pres | 0.170 |
| 10 | MF | 0.164 | HF | 0.164 |

**Paper Table 5 (KNN, 100 resamples; port = 2.5 % / mean / 97.5 %)**

| set | quantity | paper | port |
|---|---|---|---|
| P | TOE | 0.152 < 0.159 < 0.182 | 0.151 / 0.162 / 0.178 |
| P | TCE | 0.158 < 0.169 < 0.181 | 0.156 / 0.169 / 0.184 |
| P | κ | 0.707 < 0.723 < 0.737 | 0.705 / 0.724 / 0.740 |
| first two | TOE | 0.217 < 0.234 < 0.261 | 0.217 / 0.234 / 0.265 |
| first two | TCE | 0.220 < 0.238 < 0.258 | 0.224 / 0.240 / 0.262 |
| first two | κ | 0.545 < 0.571 < 0.596 | 0.540 / 0.570 / 0.598 |

Summed confusion matrix for HorWind + Hum (paper Fig. 4 KNN, rows = true Others/Breeze/Fog/HWE):
paper `49259 39927 9698 1169 / 20528 90570 1602 0 / 10024 241 46135 0 / 1071 0 0 17329`,
port `49028 40053 9709 1210 / 20539 90599 1562 0 / 9850 223 46327 0 / 965 0 0 17435`.

**Paper Table 6 (METEO+Avg2h, `--preset table6`)** – identical sequence:
HorWind2h 0.353|0.353, Hum2h 0.230|0.231, DirWind2h (O) 0.159|0.159, Rain2h 0.156|0.157,
MF (P) 0.154|0.152, Rain 0.154|0.155, HorWind 0.167|0.169, Hum 0.156|0.155,
SolarRad2h 0.155|0.152, Pres 0.144|0.145 (paper|port).

**Paper Table 7 (KNN)**: P TOE 0.144<0.163<0.208 | port 0.147/0.162/0.196; TCE 0.148<0.166<0.187 | 0.152/0.165/0.183;
κ 0.708<0.730<0.749 | 0.710/0.731/0.747. O TOE 0.149<0.158<0.169 | 0.148/0.158/0.169; TCE 0.151<0.163<0.175 | 0.150/0.163/0.176;
κ 0.718<0.734<0.750 | 0.717/0.733/0.749.

**MATLAB `.out` file (`--preset matlab_out`, only 5 resamples, stop on increase)**

| step | MATLAB | error | port | error |
|---|---|---|---|---|
| 1 | HorWind2h (4/5) | 0.381 | HorWind (3/5, HorWind2h 2/5) | 0.384 |
| 2 | DirWind2h (5/5) | 0.244 | DirWind2h (5/5) | 0.241 |
| 3 | Hum2h (4/5) | 0.141 | Hum (4/5) | 0.150 |
| 4 | HorWind (2/5, tie with Rain → lowest index) | 0.137 | HorWind2h (5/5) | 0.141 |

The raw/2-h variants are near-ties: over 30 resamples HorWind2h beats HorWind in 73 % and Hum2h beats Hum in 83 % of
the resamples, consistent with MATLAB's 4/5 votes, so with only 5 resamples the swap is sampling noise. Use ≥ 49 resamples.
