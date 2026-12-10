# Physically Based CERRA/ERA5 Predictors for Local Meteorological Events in Dunkerque — Version 5

## Working specification

This document defines a staged route from the classifications and in-situ experiments of [Sokolov et al. (2020)](https://doi.org/10.1175/JTECH-D-19-0120.1) to event classifiers driven by atmospheric reanalysis, and later to climate-model applications. The eventual targets are separate one-versus-others classifiers for:

- sea breeze;
- fog;
- high-wind event (HWE; one expert class, not specifically a convective thunderstorm);
- front passage;
- low-level jet (LLJ).

The first new experiment is deliberately narrower: **CERRA-only feasibility tests for breeze, fog, and HWE using predictors that are direct or very easy to derive**. Fronts and LLJs remain in the research design but are not part of this rapid test.

CMIP6 availability and the later climate-model transfer strategy are maintained separately in the companion document [`climate_event_predictors_cmip6_v5_AS.md`](climate_event_predictors_cmip6_v5_AS.md). This version therefore concentrates on CERRA/ERA5 development, validation, and historical reconstruction.

The word *Tier* is used as follows:

- **Tier 1 — core:** implement first for the full scientific model;
- **Tier 2 — important extension:** physically useful, but more work or partly redundant;
- **Tier 3 — optional/sensitivity:** dataset-specific, expensive, or strongly redundant.

## 1. Immediate implementation plan for Bastian

### 1.1 Phase 0 — reproduce the published in-situ experiments

Before introducing reanalysis, reproduce the principal experiments of [Sokolov et al. (2020)](https://doi.org/10.1175/JTECH-D-19-0120.1):

1. Reconstruct the published predictors from the 15-min in-situ matrix.
2. Reproduce the original four-class experiment (*others, breeze, fog, HWE*) with the published resampling and classifier settings.
3. Verify the principal result that horizontal wind and humidity are the leading features, followed by wind direction/components and solar radiation, with roughly 70–80% correct classifications for the best methods.

Reproduce the paper's **10-fold block cross-validation**, not random-row cross-validation. In Sokolov et al. the chronologically ordered campaign has been divided into ten blocks because neighbouring 15-min measurements are dependent and because fewer, longer folds could remove an entire event season. Reuse the same fold-construction code in Phase 1. Resampling of the dominant *others* class and every preprocessing or feature-selection step must be performed inside each training fold.

### 1.2 Phase 1 — rapid CERRA feasibility experiment

This experiment should be performed after Phase 0. It tests the end-to-end chain—download, time matching, spatial extraction, label conversion, rare-class fitting, and validation—before implementing accumulated fluxes or spatial derivatives. **Phase 1 requires CERRA only for the already classified campaign period, July 2013–August 2014.** The small recent labelled period should be reserved for later independent testing rather than included in this first download.

#### Simplified coastline geometry

Use local Cartesian axes with $x$ eastward and $y$ northward. Approximate the coastline by a west–east line:

$$
\boldsymbol{\tau}=(1,0),
\qquad
\mathbf n=(0,-1),
$$

where $\boldsymbol{\tau}$ is the coast tangent and $\mathbf n$ is the **inland-pointing**, southward normal.

This implies an important notation correction. CERRA defines $u$ as eastward and $v$ as northward, so the inland coast-normal wind is

$$
U_n=\mathbf V\cdot\mathbf n=-v,
$$

not $u$. The zonal component $u$ is coast-parallel in this simplified geometry. If the code uses a local variable called `u_normal`, define it explicitly as `u_normal = -v_cerra`; do not overwrite or ambiguously rename CERRA’s zonal $u$.

#### Fixed land and sea points

Let $\mathbf x_c$ be the manually fixed shoreline point close to the station at

$$
\phi_c=51^\circ03'30''\mathrm N=51.058333^\circ,
\qquad
\lambda_c=2^\circ22'00''\mathrm E=2.366667^\circ.
$$

The point should be checked visually in [Google Earth](https://earth.google.com/web/), and decimal-degree/DMS conversions can be checked with the University of Minnesota [PGC Coordinate Converter](https://applications.pgc.umn.edu/convert/). Define

$$
\mathbf x_L=\mathbf x_c+(20\ [\mathrm{km}])\,\mathbf n,
\qquad
\mathbf x_S=\mathbf x_c-(10\ [\mathrm{km}])\,\mathbf n.
$$

For the horizontal coastline approximation, convenient rounded DMS endpoints at the same longitude are

$$
\mathbf x_L=(50^\circ52'30''\mathrm N,\,2^\circ22'00''\mathrm E)
=(50.875000^\circ,\,2.366667^\circ),
$$

$$
\mathbf x_S=(51^\circ09'00''\mathrm N,\,2^\circ22'00''\mathrm E)
=(51.150000^\circ,\,2.366667^\circ).
$$

They are approximately $0.1833^\circ$ south and $0.0917^\circ$ north of $\mathbf x_c$, corresponding to about 20.4 km inland and 10.2 km offshore. Exact 20-km and 10-km meridional displacements would be about $50^\circ52'42''\mathrm N$ and $51^\circ08'54''\mathrm N$; the rounded coordinates above are adequate for selecting 5.5-km CERRA cells. The points must then be checked against the CERRA land–sea mask:

- land point: land fraction $m\geq0.8$;
- sea point: land fraction $m\leq0.2$.

For the first run, the nearest valid pure-surface CERRA cell can be taken. As a sensitivity test, the value can be replaced by the mean of the three nearest same-surface cells within about 7.5 km. The two-point 2-m air-temperature contrast is

$$
\Delta T_{LS}=T_{2m}(\mathbf x_L)-T_{2m}(\mathbf x_S).
$$

This uses the **same variable on both sides**. A land-skin minus sea-skin contrast can **later** be a separate feature; it should not be mixed with the 2-m air-temperature contrast.

#### Simplified predictor sets

**Planning Table P1. Rapid CERRA predictor sets for the Phase-1 feasibility experiment.**

| Event | Rapid predictor set | Deliberately omitted from this test | Reason for the simplified set |
|---|---|---|---|
| Breeze | $\{\Delta T_{LS},U_{n,10},V_{10},\Delta U_{n,3h},U_{n,925},RH_{2m},C_L,S_\odot\}$ | cumulative morning heating, LTS, pressure gradient, convergence | Retains thermal contrast, local wind transition, synoptic wind, humidity/cloud modulation, and an easy astronomical heating proxy. Supported by [Miller et al. (2003)](https://doi.org/10.1029/2003RG000124), the local observations of [Talbot et al. (2007)](https://doi.org/10.1007/s10546-007-9185-6), and [Sokolov et al. (2020)](https://doi.org/10.1175/JTECH-D-19-0120.1). |
| Fog | $\{RH_{2m},V_{10},C_L,\Delta T_{2m,3h},LTS_{925},U_{n,10},S_\odot\}$ | 3-h long-wave cooling, trailing precipitation, surface fluxes | Uses saturation, weak wind, low cloud, cooling, stability, advection, and day/night state without accumulated radiative fields. See [Goswami and Sarkar (2015)](https://doi.org/10.1007/s00703-015-0384-2) and [Dupont et al. (2012)](https://doi.org/10.1007/s10546-012-9699-4). |
| HWE | $\{V_{10},G_{10},V_{100},V_{925},\Delta p_{3h}\}$ | MSLP-gradient magnitude, 850-hPa vorticity, geostrophic wind, LWT | Uses direct winds/gust plus a one-point pressure tendency. It is intentionally close to the expert high-wind definition and to the dominant wind feature in [Sokolov et al. (2020)](https://doi.org/10.1175/JTECH-D-19-0120.1). |

Here $S_\odot=\max(0,\sin\alpha_\odot)$, where $\alpha_\odot$ is solar elevation at the station; calculation and Python code are given in [Appendix D.5](#d5-solar-time-sunrise-and-sunset). It is deterministic and much easier than de-accumulating surface radiation. It is a **proxy for the diurnal availability of solar heating**, not a replacement for the energy actually absorbed by land.

For this first experiment, $LTS$ predictor is excluded from the breeze set, but retained for fog ($LTS_{925}$) : it needs only $T_{925}$, $T_{2m}$, and surface pressure to be calculated. Its formula is in [Appendix D](#appendix-d-common-derived-quantities).

### 1.3 Feasibility workflow and decision rules

1. Fix and record the station coordinate, $\mathbf x_c,\mathbf x_L,\mathbf x_S$, selected CERRA grid indices, and land fractions.
2. Download only the fields marked **Rapid** in [Section 5](#5-variables-to-download).
3. Build the hourly instantaneous series using analyses at $0$ h and forecasts at $+1,+2$ h; handle the gust separately as described in [Appendix C](#appendix-c-cerra-time-handling-accumulations-and-cumulative-predictors).
4. Convert the expert 15-min labels to hourly tolerant labels using the rule in [Appendix G](#appendix-g-temporal-features-labels-rare-classes-and-validation).
5. Train three one-versus-others models. We can start, for example, with regularized logistic regression as an interpretable baseline and then test a nonlinear SML method (**to discuss with Arnaud**).
6. Apply the same 10-fold chronological block validation as in Phase 0. A forward feature selection can be applied as in the article, but selection, scaling, imputation, and majority-class resampling must occur inside each training fold.
7. Compare, for each event: (a) **downloaded direct CERRA fields only**, with no calculated predictors, and (b) the complete rapid set, which adds the simple calculated predictors in Planning Table P1. A climatology-only classifier is omitted because, at natural prevalence, it would predict *other* for these rare classes.
8. For each binary classification, report the cross-validated confusion matrix and total omission error (TOE) using the definitions in [Appendix G.4](#g4-ten-fold-block-validation-and-paper-compatible-reporting). For strict Phase-0 comparability, also retain the other Sokolov et al. measures (TE/TA, OE/PA, CE/UA, TCE, and $\kappa$).
9. Plot the discriminant/decision boundary in the plane of the first two most informative predictors. Select those predictors within the training folds; do not select them once using the complete dataset and then cross-validate.

The test is successful if the pipeline is reproducible, selects physically sound predictors, and obtains article-comparable cross-validated errors without temporal leakage.

### 1.4 Phase 3 — best model and configuration on the labelled CERRA period

Phases 1 and 2 showed that CERRA can replace the station for breeze and HWE, but not yet for fog, and that the Tier-2 blocks add almost nothing. Phase 3 uses the same labelled period (July 2013–September 2014), labels, and 10 chronological blocks to find the best classifier and configuration that CERRA can provide. Front passage is left out of Phase 3 for now (to be revisited together with additional CERRA and ERA5 data).

**Rule:** all experiments run on the cluster (Kumo-Tabular always).

**Common setup.** Phase-2 dataset (10,608 hours, tolerant labels, about 45 CERRA predictors), in-fold 1:1 resampling of *others* with 20 draws, nested block cross-validation (below), classifiers linear (logistic), KNN, LightGBM, Kumo-Tabular, SVM (RBF kernel), and RealMLP (Holzmüller et al., 2024, `pytabkit`). SVM and RealMLP are new in Phase 3; the SVM decision score is used directly (ROC AUC and the inner-loop threshold need no probabilities). Forward selection (SFS) always uses LightGBM as the proxy model, whatever the final classifier (as in SelectArena). Each comparison stays within one classifier. Outer-loop results: TOE (main measure), ROC AUC (threshold-free ranking), and the share of alarms that are true events; differences to the baselines with the paired day bootstrap of Phase 2.

**Baselines** (one classifier at a time, fixed threshold $P\geq0.5$, no nesting needed):

| Name | Predictors | Status |
|---|---|---|
| **B-P1-all** | Phase-1 rapid set, all predictors | exists for linear, KNN, LightGBM, Kumo-Tabular (Phase-2 run, set `base`); to be run for SVM, RealMLP |
| **B-P1-SFS** | Phase-1 rapid set, in-fold forward selection with TOE (LightGBM proxy) | exists for LightGBM (Phase-1 run); to be run for the other five (the Phase-1 run selected with the classifier itself, Kumo-Tabular with linear) |
| **B-P2-all** | Phase-1 set plus all Phase-2 blocks, all predictors | exists for linear, KNN, LightGBM, Kumo-Tabular (Phase-2 run, set `all`); to be run for SVM, RealMLP |
| **B-P2-SFS** | Phase-1 set plus all Phase-2 blocks, in-fold forward selection with TOE (LightGBM proxy) | to be run for all six classifiers |

**Experiments** (each changes one thing; all choices are made in the inner loop):

| Name | What changes | Question |
|---|---|---|
| **P3-Threshold** | decision threshold chosen in the inner loop instead of 0.5 | How much of the error comes from the fixed threshold? (Kumo-Tabular: ROC AUC equal to the other classifiers for breeze, TOE much worse at 0.5.) |
| **P3-Selection** | pool of all ~45 predictors for every event, plus a selection method: SFS (forward, TOE, LightGBM proxy), F-test (ANOVA), LightGBM gain, LassoNet, CD-PFN (code from SelectArena) | Can selection from the large pool beat the baselines? How stable is the selected subset across folds? |
| **P3-Tuning** | hyperparameters chosen in the inner loop (Phase-1 set) | How much does tuning add? |
| **P3-Full** | classifier, predictors, hyperparameters, and threshold chosen together | The final Phase-3 score of the frozen procedure |

P3-Threshold comes first; P3-Selection, P3-Tuning, and P3-Full use the inner-loop threshold. Further CERRA information (additional levels, neighbourhood statistics, longer histories) requires a new download and follows later.

**No optimistic selection.** Choosing the best of many configurations on the same 10 blocks overestimates its skill, especially with only 43/20/10 event days. Phase 3 therefore uses nested block cross-validation, and the reserved recent labelled period stays untouched until the configuration is frozen (Section 1.2 and Appendix G.4).

#### Nested block cross-validation

- **Outer loop:** the 10 chronological Phase-0 blocks. Each block is the test block once and is never used for any choice; every labelled hour is therefore tested exactly once, and the pooled out-of-fold predictions give TOE and ROC AUC as in Appendix G.4.
- **Inner loop:** inside the 9 training blocks, leave one block out at a time (9 inner folds). Every choice is made here: decision threshold, feature selection, hyperparameters, and the model family itself. The resampling of the *others* class is repeated inside the inner training folds; inner validation blocks stay at natural prevalence.
- **Inner score:** pool the predictions of all inner validation blocks before computing the TOE (as the Phase-1 forward selection does), because some blocks contain no events of a class (e.g. block 5 has no breeze) and fog has only 20 event days.
- **Interpretation:** the outer score estimates the skill of the *tuning procedure*; different outer folds may choose different configurations, and their choices are reported as a measure of stability. The final model is obtained by running the same inner procedure once on all 10 blocks.
- **No repeated peeking:** the search space is fixed before the outer results are inspected; changing it after looking at outer scores reintroduces optimistic selection. The reserved recent labelled period is evaluated once, with the frozen final model, as the independent test (also the validation step of Phase 4).

### 1.5 Phase 4 — long-period application and climate trends

Apply the frozen Phase-3 models to CERRA outside the labelled period, i.e. the earlier years (September 1984–June 2013) and the later years (September 2014–present), to reconstruct hourly event probabilities over the whole CERRA record and analyse trends.

1. **Data.** Download the same fields over the same crop for the whole CERRA period; use quarterly or yearly requests, because monthly requests would exceed 3,000.
2. **Prediction.** Train one final model per event on all labelled hours and predict every hour; no cross-validation is needed, the Phase-3 estimate is its error.
3. **P4-Counts (first Phase-4 experiment, on the labelled period).** Training with balanced resampling and a fixed threshold produces many false alarms (in Phases 1–2 only about 6–20% of alarms are true events; e.g. about 1,900 fog alarms for 155 fog hours), so counting alarms overestimates event frequency. Correct the probabilities for the resampling prior (and optionally an inner-loop calibration curve) and check on 2013–2014 that their sum reproduces the observed number of event hours per season; measure the count bias and the log loss.
4. **Event statistics.** Use the expected number of event hours (sum of the calibrated probabilities from P4-Counts) per season or year rather than thresholded counts, so that false alarms do not dominate the series.
5. **Homogeneity.** The observing system assimilated by CERRA changes over time (Section 7); compare the reconstructed series with independent long records (e.g. station fog and wind statistics) before interpreting trends.
6. **Validation.** Check the frozen models on the reserved recent labelled period.


## 2. Classification architecture and label prevalence

Use five separate binary targets rather than one mutually exclusive multiclass target:

$$
y_k(t)\in\{0,1\},
\qquad
k\in\{B,F,H,front,LLJ\}.
$$

This is still “one versus others,” but independent binary targets permit physically real overlaps such as a front with high wind or fog with an LLJ. If the historical expert table forces exactly one class, keep those original labels unchanged; do not manufacture overlaps retrospectively.

Using the project counts of 42,431 15-min rows gives approximate row prevalences

$$
\pi_B=\frac{1127}{42431}=2.66\%,
\qquad
\pi_F=\frac{564}{42431}=1.33\%,
\qquad
\pi_H=\frac{185}{42431}=0.44\%.
$$

These are row prevalences, not numbers of independent events. The paper reports 43 breeze days, 20 fog days, and 10 HWE days. Phase 1 therefore uses the paper-compatible row-wise confusion matrix and TOE as its primary results; episode summaries can be added later as a sensitivity analysis.

## 3. Dataset comparison

The project should begin with the comparison below; detailed descriptions, download procedures, and resource estimates follow in [Appendix A](#appendix-a-data-sources-download-and-resource-planning).

**Data Table D5. Comparison of CERRA and ERA5 for the Dunkerque project.**

| Property | CERRA | ERA5 |
|---|---|---|
| Main role here | Primary local historical and Phase-1 dataset | Robustness, synoptic context, and longer historical reconstruction |
| Coverage | Europe, September 1984–present | Global, 1940–present |
| Nominal horizontal grid | 5.5-km Lambert conformal conic | $0.25^\circ\times0.25^\circ$ CDS latitude–longitude grid |
| Time resolution relevant here | 3-hourly analyses plus hourly short forecasts | Hourly |
| Strength | Better coastline, orography, and local gradients | Consistent global fields, long record, and many direct diagnostics |
| Main restriction | Mixed analysis/forecast handling; fewer direct diagnostics | The 30-km Dunkerque land–sea transect is poorly resolved |
| Access | [CDS CERRA catalogues](https://cds.climate.copernicus.eu/datasets/reanalysis-cerra-single-levels) | [CDS ERA5 catalogues](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) |

For Phase 1, CERRA is the primary choice because its 5.5-km grid can represent separate land and sea cells near Dunkerque. ERA5 should first be used for robustness and synoptic-scale predictors rather than as a substitute for the CERRA coastal transect.

## 4. Spatial domains and collocation

At $51^\circ\mathrm N$, one degree of latitude is approximately 111.2 km and one degree of longitude is approximately 70.0 km.

**Spatial Table S1. Proposed local and synoptic domains, physical size, and approximate grid counts.**

| Domain | Bounds | Approximate size | ERA5 $0.25^\circ$ | ERA5 $0.5^\circ$ | CERRA 5.5 km |
|---|---|---:|---:|---:|---:|
| Local coastal | $50–52^\circ\mathrm N,1–4^\circ\mathrm E$ | 222 × 210 km | 9 × 13 = 117 points | 5 × 7 = 35 points | about 41 × 39 ≈ 1,600 points |
| Synoptic | $45–57^\circ\mathrm N,10^\circ\mathrm W–12^\circ\mathrm E$ | 1,334 × 1,540 km | 49 × 89 = 4,361 points | 25 × 45 = 1,125 points | about 68,000 points per time/level |

Use full-resolution CERRA on the local domain. For fronts, Lamb weather types, and broad pressure fields, ERA5 at $0.5^\circ$ is usually sufficient and much lighter than full-domain CERRA.

For station collocation:

- interpolate pressure-level $T,RH,\Phi,u,v$ and MSLP bilinearly to the station;
- for coastal land-surface fields, avoid interpolation across land and sea; select/average only cells with $m\geq0.8$;
- convert wind speed/direction to $u,v$ before interpolation—never interpolate direction angles directly;
- retain source grid indices, weights, land fraction, orography, analysis/forecast type, and forecast lead as quality-control metadata.

This operation is **spatial collocation**, not dynamical downscaling. The event classifier maps grid-scale predictors to a local class and can be described as statistical downscaling. The general curved-coast method and multi-distance sensitivity design are in [Appendix B](#appendix-b-spatial-geometry-and-interpolation).

## 5. Variables to download

“Rapid” marks the minimal CERRA feasibility download. A dash means that no direct field is listed in the corresponding standard catalogue and the quantity must be derived or omitted. **Table 1 introduces the database fields and mathematical symbols; their physical definitions and calculation formulas are given later in the event tables and Appendices C–F.**

**Table 1. CERRA and ERA5 variables to download or derive.**

| Mathematical symbol | Database parameter name | Product/source | Units | Direct/derived and comment |
|---|---|---|---|---|
| $T_{2m}$ | `2m_temperature` | CERRA/ERA5 single levels | K | **Rapid**, direct, instantaneous |
| $T_{d,2m}$ | `2m_dewpoint_temperature` | ERA5 single levels | K | ERA5 direct; derive for CERRA from $T_{2m},RH_{2m}$ |
| $RH_{2m}$ | `2m_relative_humidity` | CERRA single levels | % | **Rapid**, direct; derive for ERA5 from $T_{2m},T_{d,2m}$ |
| $q_{2m}$ | — | CERRA/ERA5 single levels | kg kg⁻¹ | Not a standard direct single-level field in this workflow; derive from $T_{2m}$ and $RH_{2m}$ or $T_{d,2m}$ together with $p_s$ |
| $T_{sk}$ | `skin_temperature` | CERRA/ERA5 single levels | K | Direct over land and water; separate contrast sensitivity |
| $T_{SST}$ | `sea_surface_temperature` | ERA5 single levels | K | ERA5 direct; CERRA sea-point skin temperature is the practical initial substitute |
| $V_{10}$ | `10m_wind_speed` | CERRA single levels | m s⁻¹ | **Rapid**, direct, instantaneous |
| $D_{10}$ | `10m_wind_direction` | CERRA single levels | degree | **Rapid**, direct meteorological direction *from*; derive $u_{10},v_{10}$ |
| $u_{10},v_{10}$ | `10m_u_component_of_wind`, `10m_v_component_of_wind` | ERA5 single levels | m s⁻¹ | ERA5 direct; CERRA derived from speed/direction |
| $G_{10}$ | `10m_wind_gust_since_previous_post_processing` | CERRA/ERA5 single-level forecast | m s⁻¹ | **Rapid**, hourly maximum since previous post-processing |
| $V_{100},D_{100}$ | `wind_speed`, `wind_direction`, height = 100 m | CERRA height levels | m s⁻¹; degree | **Rapid**, direct speed/direction; derive components |
| $u_{100},v_{100}$ | `100m_u_component_of_wind`, `100m_v_component_of_wind` | ERA5 single levels | m s⁻¹ | ERA5 direct |
| $V(z),D(z)$ | `wind_speed`, `wind_direction` | CERRA height levels | m s⁻¹; degree | 15, 30, 50, 75, 100, 150, 200, 250, 300, 400, 500 m; LLJ work |
| $T(z),p(z),RH(z)$ | `temperature`, `pressure`, `relative_humidity` | CERRA height levels | K; Pa; % | Direct at 15–500 m; supports $I_{500}$ and bulk Richardson number |
| $p_s$ | `surface_pressure` | CERRA/ERA5 single levels | Pa | **Rapid**, direct, instantaneous |
| $p_{MSL}$ | `mean_sea_level_pressure` | CERRA/ERA5 single levels | Pa | **Rapid**, direct, instantaneous |
| $C_L$ | `low_cloud_cover` | CERRA/ERA5 single levels | % CERRA; 0–1 ERA5 | **Rapid**, direct; harmonize to 0–1 |
| $C_T$ | `total_cloud_cover` | CERRA/ERA5 single levels | % CERRA; 0–1 ERA5 | Direct; harmonize to 0–1 |
| $h_{BL}$ | `boundary_layer_height` | ERA5 single levels | m | ERA5-only direct diagnostic; optional in CERRA-first model |
| $h_{CB}$ | `cloud_base_height` | ERA5 single levels | m | ERA5-only direct diagnostic |
| $E_{SW\downarrow}$ | `surface_solar_radiation_downwards` | CERRA/ERA5 single-level forecast | J m⁻² | Accumulated; see [Appendix C](#appendix-c-cerra-time-handling-accumulations-and-cumulative-predictors) |
| $E_{SW,net}$ | `surface_net_solar_radiation` | CERRA/ERA5 single-level forecast | J m⁻² | Accumulated; preferred energy for absorbed land heating |
| $E_{LW,net}$ | `surface_net_thermal_radiation` | CERRA/ERA5 single-level forecast | J m⁻² | Accumulated, downward positive |
| $E_H$ | `surface_sensible_heat_flux` | CERRA/ERA5 single-level forecast | J m⁻² | Accumulated, downward positive |
| $E_{LE}$ | `surface_latent_heat_flux` | CERRA/ERA5 single-level forecast | J m⁻² | Accumulated |
| $R$ | `total_precipitation` | CERRA/ERA5 single-level forecast | kg m⁻² CERRA; m ERA5 | CERRA accumulated from forecast start; $1\ \mathrm{kg\,m^{-2}}=1\ \mathrm{mm}$ water |
| $m$ | `land_sea_mask` | CERRA/ERA5 single levels | 0–1 | **Rapid**, invariant; download once |
| $z_s$ or $\Phi_s$ | `orography` / `geopotential` | CERRA/ERA5 invariant | m CERRA; m² s⁻² ERA5 | Download once; check units |
| $T_p$ | `temperature` | CERRA/ERA5 pressure levels | K | **Rapid** at 925 hPa; additional levels for full model |
| $RH_p$ | `relative_humidity` | CERRA/ERA5 pressure levels | % | Direct |
| $q_p$ | `specific_humidity` | ERA5 pressure levels | kg kg⁻¹ | ERA5 direct; derive for CERRA from $T_p,RH_p,p$ |
| $u_p$ | `u_component_of_wind` | CERRA/ERA5 pressure levels | m s⁻¹ | **Rapid** at 925 hPa; zonal/eastward |
| $v_p$ | `v_component_of_wind` | CERRA/ERA5 pressure levels | m s⁻¹ | **Rapid** at 925 hPa; meridional/northward |
| $\Phi_p$ | `geopotential` | CERRA/ERA5 pressure levels | m² s⁻² | Direct; $Z_p=\Phi_p/g$ |
| $\zeta_p$ | `vorticity` | ERA5 pressure levels | s⁻¹ | ERA5 direct; derive for CERRA using [Appendix E](#appendix-e-pressure-gradients-geostrophic-wind-convergence-and-vorticity) |
| $\delta_p$ | `divergence` | ERA5 pressure levels | s⁻¹ | ERA5 direct; derive for CERRA |
| profiles | $u,v,T,q$ | CERRA/ERA5 model levels | SI | CERRA model-level analyses are 3-hourly; later sensitivity only |

For the rapid experiment, pressure levels 925 hPa alone are sufficient. For the full work, download at least

$$
1000,975,950,925,900,875,850,700,500,300\ \mathrm{hPa}.
$$

For LLJs, also retain 825 and 800 hPa. Approximate standard-atmosphere heights are orientation values only and are tabulated in [Appendix I](#appendix-i-approximate-pressure-level-heights); actual heights must use $Z_p=\Phi_p/g$.

## 6. Predictor catalogue by event

The tables contain operational definitions and clickable calculation/justification links. The physical explanation and longer algorithms are collected in the appendices.

### 6.1 Sea breeze

**Table 2. Candidate sea-breeze predictors, priorities, and calculation references.**

| Tier | Predictor | Symbol | Units | Calculation/location/justification |
|---|---|---|---|---|
| 1 | Land–sea 2-m temperature contrast | $\Delta T_{LS}$ | K | $T_{2m,L}-T_{2m,S}$ at fixed 20-km land/10-km sea points; [Appendix F.1](#f1-sea-breeze); thermal forcing in [Miller et al. (2003)](https://doi.org/10.1029/2003RG000124) |
| 1 | Inland coast-normal 10-m wind | $U_{n,10}$ | m s⁻¹ | $\mathbf V_{10}\cdot\mathbf n$; in rapid geometry $U_{n,10}=-v_{10}$; local transition evidence in [Sokolov et al. (2020)](https://doi.org/10.1175/JTECH-D-19-0120.1) |
| 1 | 10-m wind speed | $V_{10}$ | m s⁻¹ | Station land collocation; breezes in Dunkerque occurred under relatively weak background winds in [Talbot et al. (2007)](https://doi.org/10.1007/s10546-007-9185-6) |
| 1 | 3-h coast-normal wind change | $\Delta U_{n,3h}$ | m s⁻¹ | $U_n(t)-U_n(t-3\,\mathrm h)$; represents the expert-observed wind transition in [Sokolov et al. (2020)](https://doi.org/10.1175/JTECH-D-19-0120.1) |
| 1 | Synoptic coast-normal wind | $U_{n,925}$ | m s⁻¹ | Pressure-level wind at station; $=-v_{925}$ in rapid geometry; background-wind control in [Allouche et al. (2023)](https://arxiv.org/abs/2302.03149) |
| 1 | Low cloud cover | $C_L$ | 0–1 | Station/local land average; modulates surface heating and is consistent with the local sunny/low-cloud criterion in [Sokolov et al. (2020)](https://doi.org/10.1175/JTECH-D-19-0120.1) |
| 1 | 2-m relative humidity | $RH_{2m}$ | % | Station land collocation; captures the marine-air transition and was a leading local feature in [Sokolov et al. (2020)](https://doi.org/10.1175/JTECH-D-19-0120.1) |
| 1 | Solar-elevation proxy | $S_\odot$ | 0–1 | $\max(0,\sin\alpha_\odot)$; rapid deterministic substitute for accumulated heating; [Appendix D.5](#d5-solar-time-sunrise-and-sunset) |
| 2 | Cumulative net solar heating | $H_{SW}$ | J m⁻² | De-accumulated net solar energy over inland land cells since sunrise; [Appendix C.3](#c3-cumulative-morning-heating) and [Miller et al. (2003)](https://doi.org/10.1029/2003RG000124) |
| 2 | Lower-tropospheric stability | $LTS_{850}$ | K | $\theta_{850}-\theta_{2m}$ at station; controls boundary-layer depth; [Appendix D.4](#d4-potential-temperature-and-lower-tropospheric-stability) |
| 2 | Cross-coastal MSLP gradient | $\nabla_n p$ | Pa km⁻¹ | Project smoothed local MSLP gradient onto $\mathbf n$; [Appendix E.1](#e1-pressure-gradient) and background-forcing analysis in [Allouche et al. (2023)](https://arxiv.org/abs/2302.03149) |
| 2 | Local low-level convergence | $C_{conv,10}$ | s⁻¹ | Positive convergence from an affine wind fit; [Appendix E.3](#e3-horizontal-convergence) |
| 2 | Land–sea skin-temperature contrast | $\Delta T_{sk}$ | K | $T_{sk,L}-T_{sk,S}$, kept separate from $\Delta T_{LS}$; [Appendix F.1](#f1-sea-breeze) |
| 2 | 925-hPa wind speed | $V_{925}$ | m s⁻¹ | Synoptic suppression/advection magnitude; partly redundant with $U_{n,925}$; [Allouche et al. (2023)](https://arxiv.org/abs/2302.03149) |
| 3 | Boundary-layer height | $h_{BL}$ | m | ERA5 direct only; useful vertical-development diagnostic but unavailable directly in CERRA |
| 3 | Upward sensible heat flux | $Q_H$ | W m⁻² | Derived from accumulated downward-positive surface sensible heat; [Appendix C.3](#c3-cumulative-morning-heating) |
| 3 | Lamb/JC flow indices | $W,S,F,Z,G_{JC}$ | index | Synoptic regime descriptors; [Appendix H](#appendix-h-lambjenkinsoncollison-weather-types) |

Rapid model:

$$
\mathcal X_{B,rapid}=
\{\Delta T_{LS},U_{n,10},V_{10},\Delta U_{n,3h},U_{n,925},RH_{2m},C_L,S_\odot\}.
$$

The full Tier-1 model should begin with the rapid set. Add $H_{SW}$, $LTS$, and $\nabla_n p$ one block at a time so their incremental skill is identifiable.

### 6.2 Fog

**Table 3. Candidate fog predictors, priorities, and calculation references.**

| Tier | Predictor | Symbol | Units | Calculation/location/justification |
|---|---|---|---|---|
| 1 | 2-m relative humidity | $RH_{2m}$ | % | CERRA direct at station land cells; leading saturation indicator and an important local feature in [Sokolov et al. (2020)](https://doi.org/10.1175/JTECH-D-19-0120.1) |
| 1 | 10-m wind speed | $V_{10}$ | m s⁻¹ | Station land collocation; weak wind supports radiation fog, while direction/advection helps distinguish marine fog; [Goswami and Sarkar (2015)](https://doi.org/10.1007/s00703-015-0384-2) |
| 1 | Low cloud cover | $C_L$ | 0–1 | Station/local land average; fog/low-stratus continuum and cloud-state proxy; [Dupont et al. (2012)](https://doi.org/10.1007/s10546-012-9699-4) |
| 1 | 3-h 2-m temperature change | $\Delta T_{2m,3h}$ | K | $T_{2m}(t)-T_{2m}(t-3\,\mathrm h)$; simple replacement for nocturnal radiative cooling in the rapid test |
| 1 | 925-hPa stability | $LTS_{925}$ | K | $\theta_{925}-\theta_{2m}$; shallow stable-layer proxy; [Appendix D.4](#d4-potential-temperature-and-lower-tropospheric-stability) and fog-layer evolution in [Dupont et al. (2012)](https://doi.org/10.1007/s10546-012-9699-4) |
| 1 | Coast-normal 10-m wind | $U_{n,10}$ | m s⁻¹ | $=-v_{10}$ in rapid geometry; separates onshore marine advection from offshore/land flow |
| 1 | Solar-elevation proxy | $S_\odot$ | 0–1 | Day/night and post-sunrise dissipation context; [Appendix D.5](#d5-solar-time-sunrise-and-sunset) |
| 2 | Dewpoint depression | $D_{Td}$ | K | $T_{2m}-T_{d,2m}$; strongly redundant with RH but directly interpretable; [Appendix D.2](#d2-saturation-vapour-pressure-relative-humidity-and-dewpoint) |
| 2 | 3-h net long-wave cooling | $C_{LW,3h}$ | J m⁻² | Negative of de-accumulated net thermal energy over the previous 3 h; [Appendix C.4](#c4-nocturnal-long-wave-cooling-and-trailing-precipitation) |
| 2 | Previous 6-h precipitation | $R_{6h}$ | mm | Sum of six hourly precipitation increments; moisture/wet-surface proxy; [Appendix C.4](#c4-nocturnal-long-wave-cooling-and-trailing-precipitation) |
| 2 | 100-to-10-m wind difference | $\Delta V_{100-10}$ | m s⁻¹ | $V_{100}-V_{10}$; simple vertical-shear/stability proxy |
| 2 | 925-hPa specific humidity | $q_{925}$ | kg kg⁻¹ | Derive from CERRA $T,RH,p$; [Appendix D.3](#d3-specific-humidity) |
| 2 | Air–sea thermal difference | $T_{2m,L}-T_{sk,S}$ | K | Coastal advection-fog sensitivity; do not confuse with the breeze $T_{2m}$-to-$T_{2m}$ contrast |
| 3 | Boundary-layer height | $h_{BL}$ | m | ERA5-only direct diagnostic |
| 3 | Cloud-base height | $h_{CB}$ | m | ERA5-only direct diagnostic; fog can make the reported base zero or missing, requiring QC |
| 3 | Surface latent heat flux | $Q_{LE}$ | W m⁻² | Optional moisture-source proxy; accumulated-field handling required |
| 3 | Soil moisture | $w_s$ | m³ m⁻³ | Optional for radiation-fog sensitivity; CERRA-Land may be preferable for soil work |
| 3 | Bulk Richardson number | $Ri_B$ | 1 | Stability/shear ratio from 2–100 m or other fixed bracketing heights; [Appendix D.4](#d4-potential-temperature-and-lower-tropospheric-stability) |

Rapid model:

$$
\mathcal X_{F,rapid}=
\{RH_{2m},V_{10},C_L,\Delta T_{2m,3h},LTS_{925},U_{n,10},S_\odot\}.
$$

Do not include both $RH_{2m}$ and $D_{Td}$ in the first small linear model without a collinearity check. The long-wave predictor is physically useful but postponed until the accumulation pipeline is validated.

### 6.3 High-wind event

**Table 4. Candidate high-wind-event predictors, priorities, and calculation references.**

| Tier | Predictor | Symbol | Units | Calculation/location/justification |
|---|---|---|---|---|
| 1 | 10-m wind speed | $V_{10}$ | m s⁻¹ | Station land collocation; closest CERRA analogue to the expert HWE definition and the leading local feature in [Sokolov et al. (2020)](https://doi.org/10.1175/JTECH-D-19-0120.1) |
| 1 | Hourly maximum gust | $G_{10}$ | m s⁻¹ | Direct forecast-only field, maximum since previous post-processing; official definition in the [CERRA catalogue](https://cds.climate.copernicus.eu/datasets/reanalysis-cerra-single-levels) |
| 1 | 100-m wind speed | $V_{100}$ | m s⁻¹ | Direct CERRA height-level wind; elevated momentum reservoir and less surface-roughness damping |
| 1 | 925-hPa wind speed | $V_{925}$ | m s⁻¹ | Direct pressure-level wind at station; large-scale low-level flow and downward-mixing potential |
| 1 | 3-h MSLP tendency | $\Delta p_{3h}$ | Pa | $p_{MSL}(t)-p_{MSL}(t-3\,\mathrm h)$ at station; simple cyclone/front approach proxy |
| 2 | Synoptic MSLP-gradient magnitude | $\lVert\nabla p_{MSL}\rVert$ | Pa km⁻¹ | Plane fit over 150–250 km; pressure-gradient forcing; [Appendix E.1](#e1-pressure-gradient) |
| 2 | 850-hPa relative vorticity | $\zeta_{850}$ | s⁻¹ | Derived from CERRA $u_{850},v_{850}$; cyclone/trough proxy; detailed algorithm in [Appendix E.4](#e4-relative-vorticity-from-cerra) |
| 2 | 925-to-10-m wind contrast | $V_{925}-V_{10}$ | m s⁻¹ | Downward momentum-transfer potential; interpret jointly with stability |
| 2 | Low-level stability | $LTS_{925}$ | K | Mixing control; [Appendix D.4](#d4-potential-temperature-and-lower-tropospheric-stability) |
| 2 | Geostrophic wind speed | $V_g$ | m s⁻¹ | From smoothed MSLP or 925-hPa geopotential; [Appendix E.2](#e2-geostrophic-wind) |
| 2 | 3-h maximum gust | $G_{10,max,3h}$ | m s⁻¹ | Trailing maximum of hourly gusts; persistence and short-peak robustness |
| 2 | Jenkinson gale index | $G_{JC}$ | index | Synoptic flow/vorticity combination; [Appendix H](#appendix-h-lambjenkinsoncollison-weather-types) and [Jones et al. (2013)](https://doi.org/10.1002/joc.3498) |
| 3 | Surface stress magnitude | $\lVert\boldsymbol\tau_s\rVert$ | N m⁻² | Direct CERRA momentum-flux components; surface-coupling sensitivity |
| 3 | Cyclone-centre distance/depth | $d_c,\Delta p_c$ | km; Pa | Requires objective cyclone tracking; later synoptic extension |

Rapid model:

$$
\mathcal X_{H,rapid}=
\{V_{10},G_{10},V_{100},V_{925},\Delta p_{3h}\}.
$$

This is a sound feasibility model. Add the pressure gradient and vorticity only after the simple extraction and validation pipeline works. Their absence may reduce physical discrimination between synoptic windstorms and isolated local gusts, but the expert target combines all HWEs, so that distinction is not required in Phase 1.

### 6.4 Front passage

Fronts are not part of the rapid CERRA experiment. Their main spatial diagnostics should be computed on the synoptic domain, preferably using ERA5 first.

**Table 5. Candidate front-passage predictors, priorities, and calculation references.**

| Tier | Predictor | Symbol | Units | Calculation/location/justification |
|---|---|---|---|---|
| 1 | Distance to nearest front | $d_f$ | km | Objective 850-hPa wet-bulb-potential-temperature front mask; [Appendix F.4](#f4-objective-front-passage) and [Sansom and Catto (2024)](https://doi.org/10.5194/gmd-17-6137-2024) |
| 1 | Nearest-front intensity | $G_f$ | K (100 km)⁻¹ | $\lVert\nabla\theta_w\rVert$ at nearest detected front; same reference/method |
| 1 | 3-h 2-m temperature change | $\Delta T_{2m,3h}$ | K | Station transition; frontal air-mass change |
| 1 | 3-h humidity change | $\Delta RH_{2m,3h}$ | percentage points | Station transition; use points rather than percent change |
| 1 | 3-h vector wind change | $\Delta V_{vec,3h}$ | m s⁻¹ | Component-vector change avoids direction wraparound; [Appendix F.4](#f4-objective-front-passage) |
| 1 | 3-h MSLP change | $\Delta p_{3h}$ | Pa | Station transition |
| 1 | Previous 3-h precipitation | $R_{3h}$ | mm | Trailing hourly increments; [Appendix C.4](#c4-nocturnal-long-wave-cooling-and-trailing-precipitation) |
| 2 | Front approach speed | $c_f$ | km h⁻¹ | Change in $d_f$ over 3 h; [Appendix F.4](#f4-objective-front-passage) |
| 2 | 925-hPa convergence | $C_{925}$ | s⁻¹ | Derived spatial wind field; [Appendix E.3](#e3-horizontal-convergence) |
| 2 | 850-hPa vorticity | $\zeta_{850}$ | s⁻¹ | Derived cyclone/trough context; [Appendix E.4](#e4-relative-vorticity-from-cerra) |
| 2 | Local 850-hPa thermal gradient | $G_{\theta_w,0}$ | K (100 km)⁻¹ | At/near station; [Sansom and Catto (2024)](https://doi.org/10.5194/gmd-17-6137-2024) |
| 3 | Cold-air advection | $CAA_{850}$ | K s⁻¹ | $-\mathbf V_{850}\cdot\nabla T_{850}$; spatial derivative required |
| 3 | LWT/JC circulation indices | LWT, $F,Z$ | category/index | Synoptic context; [Appendix H](#appendix-h-lambjenkinsoncollison-weather-types) |

Compact full model:

$$
\mathcal X_{front}^{(1)}=
\{d_f,G_f,\Delta T_{2m,3h},\Delta RH_{2m,3h},
\Delta V_{vec,3h},\Delta p_{3h},R_{3h}\}.
$$

### 6.5 Low-level jet

The initial target is Pauline’s lidar-based LLJ/no-LLJ classification. Modeled core height and intensity are predictors now and can become regression targets later.

**Table 6. Candidate low-level-jet predictors, priorities, and calculation references.**

| Tier | Predictor | Symbol | Units | Calculation/location/justification |
|---|---|---|---|---|
| 1 | Maximum low-level wind | $V_c$ | m s⁻¹ | Maximum modeled wind from 100 to 1,500 m; [Appendix F.5](#f5-low-level-jet-profile) and North Sea evaluation by [Kalverla et al. (2019)](https://doi.org/10.5194/wes-4-193-2019) |
| 1 | Height of modeled maximum | $z_c$ | m | Actual height of $V_c$; use CERRA height levels plus pressure-level geopotential |
| 1 | Wind decrease above maximum | $J_{abs}$ | m s⁻¹ | Core speed minus minimum above core; profile-shape definition in [Appendix F.5](#f5-low-level-jet-profile) and comparison of LLJ definitions in [Roots et al. (2025)](https://amt.copernicus.org/articles/18/1269/2025/) |
| 1 | Vector shear below core | $S_{below}$ | s⁻¹ | Use the nearest valid level 100–400 m below the core; exact rule in [Appendix F.5](#f5-low-level-jet-profile) |
| 1 | Surface-to-core contrast | $V_c-V_{10}$ | m s⁻¹ | Detects an elevated maximum separated from surface friction |
| 1 | Inversion/stability strength | $I_{500}$ | K | $\theta_{500m}-\theta_{2m}$; stable-boundary-layer association in [Baas et al. (2009)](https://doi.org/10.1175/2009JAMC1965.1) |
| 1 | Time since sunset | $t_{sunset}$ | h | Astronomical time; inertial/nocturnal LLJ context; [Appendix D.5](#d5-solar-time-sunrise-and-sunset) |
| 2 | Relative jet excess | $J_{rel}$ | 1 | $J_{abs}/V_c$; size-normalized profile shape |
| 2 | Shear above core | $S_{above}$ | s⁻¹ | Nearest valid level 100–500 m above core; [Appendix F.5](#f5-low-level-jet-profile) |
| 2 | Core coast-normal wind | $U_{n,c}$ | m s⁻¹ | Project core $u,v$ onto $\mathbf n$; coastal-jet orientation |
| 2 | 925-hPa/geostrophic wind | $V_{925}$ or $V_{g,925}$ | m s⁻¹ | Synoptic forcing; [Appendix E.2](#e2-geostrophic-wind) |
| 2 | Previous 2-h jet-excess mean | $\overline J_{abs,2h}$ | m s⁻¹ | Persistence; use predicted physical history, not past expert labels |
| 3 | Surface sensible heat flux | $Q_H$ | W m⁻² | Nocturnal coupling/decoupling sensitivity; accumulated handling required |
| 3 | Native model-level profile | $u(z),v(z),T(z),q(z)$ | SI | CERRA 3-hourly analyses; later sensitivity |

Compact full model:

$$
\mathcal X_{LLJ}^{(1)}=
\{V_c,z_c,J_{abs},S_{below},V_c-V_{10},I_{500},t_{sunset}\}.
$$

## 7. CERRA restrictions and recommended hierarchy

CERRA should be the starting reanalysis for the 2013–2014 training period because its 5.5-km grid can distinguish the proposed offshore and inland points. Important restrictions are:

1. high-resolution analyses are 3-hourly; hourly rows mix analyses and short forecasts;
2. gust, precipitation, and several radiative fields are forecast-only;
3. accumulated variables use more than one accumulation convention and require variable-specific checks;
4. direct ERA5 diagnostics such as boundary-layer height, cloud-base height, SST, and 2-m dewpoint are not all present in standard CERRA products;
5. CERRA model levels are high-volume and 3-hourly;
6. the observing system changes over 1984–present, so apparent long-term changes require homogeneity checks.

Recommended hierarchy:

- **Phase 1:** purely CERRA rapid models;
- **Phase 2:** CERRA Tier-1/Tier-2 models, adding accumulated and spatial predictors carefully;
- **Phase 3:** best model and configuration on the labelled CERRA period ([Section 1.4](#14-phase-3--best-model-and-configuration-on-the-labelled-cerra-period));
- **Phase 4:** long-period application and climate trends ([Section 1.5](#15-phase-4--long-period-application-and-climate-trends));
- **robustness:** an ERA5 model using the same scale-aware definitions.

The later climate-model transfer is intentionally separated into [`climate_event_predictors_cmip6_v5.md`](climate_event_predictors_cmip6_v5.md).


---

## Appendix A: Data sources, download, and resource planning

### A.1 CERRA

[CERRA](https://cds.climate.copernicus.eu/datasets/reanalysis-cerra-single-levels) is the Copernicus European Regional Reanalysis. The high-resolution product covers Europe on a Lambert conformal conic grid at approximately 5.5 km from **September 1984 to present**. Analyses are 3-hourly; forecasts are hourly for leads $1$–$6$ h and then 3-hourly to 30 h. The catalogue is updated monthly. CERRA is driven at its lateral boundaries by ERA5 and assimilates additional observations. Its grid is a major advantage for the 10–30-km Dunkerque transect, although effective resolution is coarser than one grid interval and coastal cells can remain mixed.

Relevant catalogue entries are:

- [CERRA single levels](https://cds.climate.copernicus.eu/datasets/reanalysis-cerra-single-levels): near-surface fields, clouds, pressure, gusts, fluxes, precipitation, and invariants;
- [CERRA height levels](https://cds.climate.copernicus.eu/datasets/reanalysis-cerra-height-levels): fields at 15–500 m;
- [CERRA pressure levels](https://cds.climate.copernicus.eu/datasets/reanalysis-cerra-pressure-levels): 29 levels from 1000 to 1 hPa;
- [CERRA model levels](https://cds.climate.copernicus.eu/datasets/reanalysis-cerra-model-levels): native profiles, but high-volume and 3-hourly analyses only.

#### CERRA download procedure

1. Create or sign in to a Climate Data Store account and accept each dataset licence once.
2. Open the dataset's **Download** tab and select product type (`analysis` or `forecast`), variable, date/time, level, and forecast lead.
3. For Phase 1, request July 2013–August 2014 only and begin with a few days to verify variable names, units, projection, valid times, and forecast leads.
4. Click **Show API request code** and copy the generated request. This is safer than hand-writing request keys.
5. Configure `cdsapi` using the official [CDS API instructions](https://cds.climate.copernicus.eu/how-to-api).
6. Submit separate, restartable requests for instantaneous single-level fields, forecast-only gusts, height-level fields, and pressure-level fields.
7. Save GRIB2 unchanged as the raw archive. Subset the Dunkerque domain during retrieval when possible; otherwise crop immediately in a reproducible local step.

Official API pattern:

```python
import cdsapi

client = cdsapi.Client()
client.retrieve(
    "<dataset-short-name>",
    {  # paste the selection generated by the catalogue form
        "<selection-key>": ["<selection-value>"]
    },
    "target.grib",
)
```

Do not use the placeholders literally. Commit the tested request as a small script and record dataset DOI, retrieval date, requested domain, cycle time, and lead hour.

### A.2 ERA5

[ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) is the fifth-generation ECMWF global reanalysis. The standard CDS subset covers **1940 to present**, is hourly, and is distributed on a $0.25^\circ\times0.25^\circ$ regular grid—about 27.8 km north–south and 17.5 km east–west at $51^\circ\mathrm N$. ERA5 is updated daily with about five days' latency as ERA5T; final data can replace ERA5T two to three months later if serious issues are detected.

Relevant entries are:

- [ERA5 hourly single levels](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels);
- [ERA5 hourly pressure levels](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels), with 37 levels from 1000 to 1 hPa;
- [ERA5 complete/native-level access](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-complete) only when native model-level detail is essential.

Use the same CDS web/API workflow as for CERRA, but keep ERA5 request scripts separate because the products use different dataset names, time conventions, and accumulation handling. ERA5 is valuable for a longer record, robustness tests, and synoptic predictors. It is less suitable for representing two points separated by only 30 km across the Dunkerque coast.

### A.3 Storage-volume assumptions

The following estimates describe **uncompressed processed numeric arrays**, not guaranteed CDS transfer sizes. For `float32`, define

$$
B_{raw}=4N_tN_gN_{eq},
$$

where $N_t$ is the number of valid times, $N_g$ the number of horizontal grid cells, and $N_{eq}$ the number of scalar variable-level fields. One variable at ten pressure levels therefore contributes ten equivalent fields. GRIB packing can reduce raw downloads, while NetCDF/Zarr metadata, coordinates, masks, duplicate forecast cycles, temporary arrays, and intermediate predictors increase working storage.

The classified period July 2013–August 2014 contains 427 days or 10,248 hourly valid times. For full-archive planning, the table uses a transparent cutoff of **30 June 2026**: 41.83 years for CERRA (September 1984–June 2026) and 86.5 years for ERA5 (January 1940–June 2026). These endpoints are sizing assumptions, not a guarantee that every requested variable is complete to that exact day; inspect the catalogue before retrieval.

**Appendix Table A1. Planning bundles used for storage estimates.**

| Bundle | Definition | Time step | CERRA grid cells | ERA5 grid cells |
|---|---|---:|---:|---:|
| Rapid local | 13 time-varying scalar fields needed for the Phase-1 breeze/fog/HWE experiment | 1 h | about 1,600 in the local box | 117 in the local box |
| Extended local | 25 scalar fields, allowing additional surface, height-level, flux, and diagnostic predictors | 1 h | about 1,600 | 117 |
| One-level synoptic | MSLP plus five fields at one pressure level ($N_{eq}=6$) | 3 h | about 68,000 in the synoptic box | 4,361 in the synoptic box |
| Ten-level synoptic | MSLP plus five variables at ten pressure levels ($N_{eq}=51$) | 3 h | about 68,000 | 4,361 |

The rapid bundle count excludes invariant land–sea mask/orography because they are downloaded once. It treats speed and direction as stored fields where needed; if only components are kept, the count remains approximately the same. The extended bundle is a planning envelope, not a mandatory download list.

**Appendix Table A2. Estimated uncompressed `float32` array volumes (decimal GB).**

| Dataset and bundle | One 365-day year | Classified 427 days | Nominal full archive through June 2026 |
|---|---:|---:|---:|
| CERRA rapid local | 0.729 GB | 0.853 GB | 30.5 GB |
| ERA5 rapid local | 0.053 GB | 0.062 GB | 4.6 GB |
| CERRA extended local | 1.402 GB | 1.640 GB | 58.6 GB |
| ERA5 extended local | 0.102 GB | 0.120 GB | 8.9 GB |
| CERRA one-level synoptic | 4.765 GB | 5.575 GB | 199.4 GB |
| ERA5 one-level synoptic | 0.306 GB | 0.358 GB | 26.4 GB |
| CERRA ten-level synoptic | 40.506 GB | 47.387 GB | 1,694.5 GB (1.69 TB) |
| ERA5 ten-level synoptic | 2.598 GB | 3.039 GB | 224.7 GB |

These estimates show why CERRA should be retained at full resolution only over the local coastal box, while broad synoptic fields should normally come from ERA5. Downloading a ten-level CERRA synoptic archive is technically possible but inefficient for the present project.

The formula above makes rescaling straightforward. For example, doubling the number of fields or retaining both analysis and forecast copies doubles $B_{raw}$; switching an hourly bundle to 3-hourly reduces its state-array volume by about a factor of three.

## Appendix B: Spatial geometry and interpolation

### B.1 General coastline tangent and normal

The rapid test uses a manually fixed horizontal coast. For the full model, derive a local coastline from the CERRA land–sea-mask $m=0.5$ contour. Within approximately 20–30 km of the shoreline point nearest the station:

1. collect contour coordinates in a metric projection;
2. fit a line by principal-component analysis or orthogonal regression;
3. take its unit direction as the coast tangent $\boldsymbol\tau$;
4. rotate by $90^\circ$ to obtain the candidate normal;
5. choose its sign toward increasing land fraction, giving the inland normal $\mathbf n$.

For earth-relative wind $\mathbf V=(u,v)$,

$$
U_n=u n_x+v n_y,
\qquad
U_\tau=u\tau_x+v\tau_y.
$$

Positive $U_n$ then always means flow toward land. This is preferable to a compass-sector rule and is transferable to curved coastline segments.

### B.2 Transect points and spatial sensitivity

The core full-model transect remains 20 km inland and 10 km offshore. Candidate sensitivity points are 10, 20, and 30 km inland plus 10 and 20 km offshore. Do not put every contrast into a first small model; they will be strongly correlated.

A compact alternative is a cross-shore linear slope. Fit

$$
T_{2m}(d)=a_T+b_Td
$$

to same-surface point values, where $d>0$ inland. Then $b_T$ has units K km⁻¹ and summarizes several distances. Compare the two-point $\Delta T_{LS}$ and $b_T$ through blocked validation.

For surface fields, a pure-cell nearest-neighbour or same-surface local mean is safer than bilinear interpolation across the shoreline. For upper-air fields and MSLP, ordinary bilinear interpolation to the station is appropriate.

## Appendix C: CERRA time handling, accumulations, and cumulative predictors

### C.1 Using analysis and forecast.

For **instantaneous fields** such as $T_{2m},RH_{2m},V_{10},p_{MSL},T_{925},u_{925},v_{925}$, the preferred hourly sequence is:

**Appendix Table C1. Preferred CERRA source for instantaneous hourly valid times.**

| Valid time relative to a 12 UTC cycle | Preferred source |
|---:|---|
| 12 UTC | 12 UTC analysis, lead 0 |
| 13 UTC | 12 UTC forecast, lead +1 h |
| 14 UTC | 12 UTC forecast, lead +2 h |
| 15 UTC | 15 UTC analysis, lead 0 |

Thus a $+3$-h instantaneous forecast is not needed for the most predictors when the new 15 UTC analysis is available.

However, **forecast-only interval quantities** still need the $+3$-h product from the 12 UTC cycle. The 15 UTC analysis does not provide the gust maximum or the forecast accumulation for the hour 14–15 UTC. Therefore:

- instantaneous state at 15 UTC: use the 15 UTC analysis;
- gust valid for 14–15 UTC: use lead $+3$ h from the 12 UTC forecast;
- the third hourly precipitation/radiation/flux increment: derive it from lead $+3$ h of the 12 UTC forecast.

This separation should be represented explicitly in the processed dataset with `source_type`, `cycle_time`, and `lead_hour` fields.

### C.2 De-accumulation

The [CERRA single-level documentation](https://cds.climate.copernicus.eu/datasets/reanalysis-cerra-single-levels) states that surface fluxes such as net solar, net thermal, sensible, and latent heat are accumulated since the last analysis, whereas total precipitation and direct short-wave radiation are accumulated from forecast start. For short $+1,+2,+3$-h sequences, both cases can be de-accumulated as

$$
E_1=A_1,
\qquad
E_2=A_2-A_1,
\qquad
E_3=A_3-A_2,
$$

followed by a reset at the next 3-hourly cycle. Here $A_k$ is the stored accumulation at lead $k$, and $E_k$ is the energy or water amount during the $k$-th hour.

Concrete precipitation example for the 12 UTC cycle:

**Appendix Table C2. Worked CERRA de-accumulation example for precipitation.**

| Forecast lead | Stored accumulation $A_k$ | Hourly increment | Valid interval |
|---:|---:|---:|---|
| +1 h | 0.2 kg m⁻² | $E_1=0.2$ kg m⁻² | 12–13 UTC |
| +2 h | 0.8 kg m⁻² | $E_2=0.8-0.2=0.6$ kg m⁻² | 13–14 UTC |
| +3 h | 1.1 kg m⁻² | $E_3=1.1-0.8=0.3$ kg m⁻² | 14–15 UTC |

At 15 UTC the accumulation resets for the new forecast cycle. Lead $+1$ from 15 UTC then represents 15–16 UTC.

For an interval energy $E$ in J m⁻², the mean flux is

$$
\overline Q=\frac{E}{\Delta t},
\qquad
\Delta t=3600\ \mathrm s.
$$

Quality control must check monotonicity for non-negative accumulations such as precipitation, physically allowed signs for net/turbulent fluxes, duplicate valid times, missing leads, and cycle resets. Negative precipitation increments indicate a time-handling error. Negative sensible-heat or net-long-wave values can be physically valid because of the downward-positive convention.

For standard hourly ERA5 CDS products, accumulated values are generally presented for the preceding output interval. Do not automatically apply the CERRA three-lead differencing recipe to ERA5. Follow the [ERA5 accumulation documentation](https://confluence.ecmwf.int/plugins/viewsource/viewpagesrc.action?pageId=76414402), verify one day numerically, and keep ERA5 and CERRA time-processing functions separate.

### C.3 Cumulative morning heating

Define astronomical sunrise $t_{sr}$ as the time when solar elevation crosses $-0.833^\circ$ upward; the offset approximates refraction and the solar disk radius. Details are in [Appendix D.5](#d5-solar-time-sunrise-and-sunset).

For a valid time $t$, the cumulative net solar energy absorbed by inland land is

$$
H_{SW}(t)=
\sum_{k:\,I_k\subset[t_{sr},\,\min(t,t_{ss})]}
E_{SW,net,L,k},
$$

where $I_k$ is an hourly interval and $t_{ss}$ is sunset. If sunrise falls inside an hourly interval, weight that interval by the fraction after sunrise or, more simply for an initial implementation, use the interval midpoint and document the approximation. Set $H_{SW}=0$ before sunrise; after sunset either hold the daily total or exclude nighttime rows for breeze analysis. The choice must be fixed before model fitting.

Use the land point/land-cell average around 20 km inland, not the mixed station coastal cell. The associated interval-mean net solar flux is

$$
Q_{SW,net,k}=\frac{E_{SW,net,L,k}}{3600\ \mathrm s}.
$$

An alternative cumulative upward sensible heating is

$$
H_H(t)=-\sum_k E_{H,L,k},
$$

because CERRA and ERA5 use downward-positive fluxes. The instantaneous upward sensible heat flux is

$$
Q_H=-\frac{E_H}{\Delta t}.
$$

$H_{SW}$, $H_H$, solar elevation, cloud cover, and $\Delta T_{LS}$ will be correlated. Introduce them by predictor blocks rather than all at once.

### C.4 Nocturnal long-wave cooling and trailing precipitation

For the preceding three complete hours, define positive net long-wave cooling as

$$
C_{LW,3h}(t)=
-\sum_{k=t-2h}^{t}E_{LW,net,k}.
$$

With downward-positive convention, nocturnal $E_{LW,net}$ is usually negative, so $C_{LW,3h}$ is positive for net radiative energy loss. Do not clip daytime positive values silently; instead add a night flag or calculate this predictor only when the solar elevation is below zero.

Trailing precipitation is calculated from de-accumulated hourly increments $r_k$:

$$
R_{Nh}(t)=\sum_{k=0}^{N-1}r(t-k),
\qquad N\in\{3,6,12\}.
$$

Use only past and current intervals for prediction/nowcasting. A centred sum would leak future information.

## Appendix D: Common derived quantities

### D.1 Wind components and speed

For meteorological direction $D$, measured clockwise from north and describing where wind comes **from**,

$$
u=-V\sin D,
\qquad
v=-V\cos D,
$$

with $D$ in radians inside the trigonometric functions. Conversely,

$$
V=\sqrt{u^2+v^2}.
$$

Interpolate $u,v$, not $D$. For the rapid horizontal-coast approximation, $U_n=-v$.

Temporal changes are

$$
\Delta X_{1h}=X(t)-X(t-1\,\mathrm h),
\qquad
\Delta X_{3h}=X(t)-X(t-3\,\mathrm h).
$$

Use both the state and its change when physically justified: $u,v$ describe the current flow, whereas changes describe an onset or passage.

### D.2 Saturation vapour pressure, relative humidity, and dewpoint

Using the [Bolton (1980)](https://doi.org/10.1175/1520-0493(1980)108%3C1046:TCOEPT%3E2.0.CO;2) liquid-water approximation with Celsius temperature $T_C=T-273.15$,

$$
e_s(T_C)=6.112\exp\left(\frac{17.67T_C}{T_C+243.5}\right)\ \mathrm{hPa}.
$$

For ERA5,

$$
RH_{2m}=100\frac{e_s(T_{d,2m})}{e_s(T_{2m})}.
$$

Thus relative humidity is explicitly a function of both air temperature and vapour pressure. If $RH$ and $T$ are known, the actual vapour pressure is

$$
e=\frac{RH}{100}e_s(T).
$$

For CERRA, derive dewpoint from direct $RH_{2m}$:

$$
\gamma=\ln\left(\frac{RH}{100}\right)
+\frac{17.67T_C}{T_C+243.5},
$$

$$
T_{d,C}=\frac{243.5\gamma}{17.67-\gamma},
\qquad
T_d=T_{d,C}+273.15.
$$

Then

$$
D_{Td}=T_{2m}-T_{d,2m}.
$$

CERRA’s documented RH uses mixed-phase saturation below $0^\circ\mathrm C$ and ice below $-23^\circ\mathrm C$. The liquid-water formula is adequate for an initial temperate Dunkerque implementation, but a final winter-quality pipeline should reproduce the ECMWF mixed-phase convention and record which formula was used.

### D.3 Specific humidity

At pressure $p$, with vapour pressure $e=(RH/100)e_s(T)$,

$$
q=\frac{\epsilon e}{p-(1-\epsilon)e},
\qquad
\epsilon=0.622,
$$

using the same pressure units for $e$ and $p$. This derives $q_{925}$ from CERRA pressure-level $T,RH$.

The inverse relation, useful whenever specific humidity is supplied directly, is

$$
e=\frac{q p}{\epsilon+(1-\epsilon)q},
\qquad
RH=100\frac{e}{e_s(T)}.
$$

At 2 m, use $p_s$ as the pressure approximation. At a pressure level, use that level's pressure exactly.

**Appendix Table D1. Direct and derived humidity quantities in CERRA and ERA5.**

| Quantity | CERRA | ERA5 |
|---|---|---|
| $RH_{2m}$ | Direct `2m_relative_humidity` | Derive from direct $T_{2m},T_{d,2m}$ |
| $T_{d,2m}$ | Derive from $T_{2m},RH_{2m}$ | Direct `2m_dewpoint_temperature` |
| $q_{2m}$ | Derive from $T_{2m},RH_{2m},p_s$ | Derive from $T_{2m},T_{d,2m},p_s$ |
| $RH_p$ | Direct on pressure levels | Direct on pressure levels |
| $q_p$ | Derive from $T_p,RH_p,p$ | Direct `specific_humidity` on pressure levels |


### D.4 Potential temperature and lower-tropospheric stability

Potential temperature is

$$
\theta=T\left(\frac{p_0}{p}\right)^\kappa,
\qquad
p_0=1000\ \mathrm{hPa},
\qquad
\kappa=R_d/c_p\approx0.2854.
$$

At 2 m, use surface pressure:

$$
\theta_{2m}=T_{2m}\left(\frac{p_0}{p_s}\right)^\kappa.
$$

Then

$$
LTS_{925}=\theta_{925}-\theta_{2m},
\qquad
LTS_{850}=\theta_{850}-\theta_{2m}.
$$

All quantities should be collocated to the station or the same land neighbourhood. Positive $LTS$ indicates potential temperature increasing upward, but this bulk index does not resolve a shallow surface inversion and should not be overinterpreted.

For two fixed heights $z_1<z_2$, a bulk Richardson number is

$$
Ri_B=
\frac{g}{\overline{\theta_v}}
\frac{[\theta_v(z_2)-\theta_v(z_1)](z_2-z_1)}
{[u(z_2)-u(z_1)]^2+[v(z_2)-v(z_1)]^2}.
$$

Prefer virtual potential temperature, $\theta_v\approx\theta(1+0.61q)$; ordinary $\theta$ is an acceptable first sensitivity if humidity is unavailable. For CERRA, a reproducible choice is $z_1=15$ m and $z_2=100$ m using height-level $T,p,RH,V,D$. Cap or mark missing cases with nearly zero wind difference because $Ri_B$ can otherwise become numerically extreme. It is optional rather than a rapid predictor because $LTS_{925}$ is simpler and more robust.

### D.5 Solar time, sunrise, and sunset

Calculate solar elevation $\alpha_\odot(t,\phi,\lambda)$ from UTC time and station latitude/longitude with the NREL Solar Position Algorithm of [Reda and Andreas (2004)](https://doi.org/10.1016/j.solener.2003.12.003). The `pvlib` [`get_solarposition`](https://pvlib-python.readthedocs.io/en/stable/reference/generated/pvlib.solarposition.get_solarposition.html) implementation exposes this as method `nrel_numpy`, and [`get_sun_rise_set_transit`](https://pvlib-python.readthedocs.io/en/latest/reference/generated/pvlib.location.Location.get_sun_rise_set_transit.html) calculates sunrise and sunset with the same SPA family. Use the standard apparent-sunrise threshold

$$
\alpha_\odot=-0.833^\circ.
$$

Define:

- sunrise $t_{sr}$: first upward crossing of $-0.833^\circ$;
- sunset $t_{ss}$: downward crossing;
- rapid solar proxy $S_\odot=\max(0,\sin\alpha_\odot)$;
- time since sunset: elapsed hours since the most recent $t_{ss}$, set missing during daylight if preferred.

Concrete Python example:

```python
import numpy as np
import pandas as pd
from pvlib import solarposition
from pvlib.location import Location

# Replace with the final frozen station coordinate if it differs.
LAT = 51.058333
LON = 2.366667

times = pd.date_range(
    "2013-07-01 00:00",
    "2013-07-02 00:00",
    freq="1h",
    inclusive="left",
    tz="UTC",
)

sun_position = solarposition.get_solarposition(
    times,
    latitude=LAT,
    longitude=LON,
    method="nrel_numpy",
)
alpha_sun = sun_position["apparent_elevation"]  # degrees
solar_proxy = np.maximum(0.0, np.sin(np.deg2rad(alpha_sun)))

site = Location(LAT, LON, tz="UTC", name="Dunkerque")
days = pd.DatetimeIndex(times.normalize().unique())
solar_events = site.get_sun_rise_set_transit(days, method="spa")
sunrise = solar_events["sunrise"]
sunset = solar_events["sunset"]
```

If sunrise is instead obtained by explicitly finding a crossing in `alpha_sun`, calculate the position at a finer interval (for example, 1 min) and linearly interpolate the crossing of $-0.833^\circ$. Hourly samples alone are too coarse to define $t_{sr}$ accurately for cumulative heating.

Use UTC internally and convert only for presentation. Europe/Paris civil time has daylight-saving changes and should not be used to calculate solar geometry.

## Appendix E: Pressure gradients, geostrophic wind, convergence, and vorticity

### E.1 Pressure gradient

Over a local metric grid with $x$ east and $y$ north, fit a plane to MSLP within a selected radius:

$$
p(x,y)=a+bx+cy.
$$

Then

$$
\nabla p=(b,c),
\qquad
\lVert\nabla p\rVert=\sqrt{b^2+c^2},
\qquad
\nabla_n p=b n_x+c n_y.
$$

Use a 50–75 km radius for a local cross-coastal gradient and 150–250 km for synoptic forcing. Coordinates must be in metres; convert reported units to Pa km⁻¹ afterward. A plane fit is more stable than a two-point difference, whereas a centred transect difference is a transparent verification:

$$
\nabla_n p\approx
\frac{p(\mathbf x_0+d\mathbf n)-p(\mathbf x_0-d\mathbf n)}{2d}.
$$

### E.2 Geostrophic wind

From a smoothed MSLP field,

$$
u_g=-\frac{1}{f\rho}\frac{\partial p}{\partial y},
\qquad
v_g=\frac{1}{f\rho}\frac{\partial p}{\partial x},
$$

where $f=2\Omega\sin\phi$ and $\rho\approx p/(R_dT_v)$. This is an estimated large-scale near-surface geostrophic wind, not a wind “at” 10 m.

At 925 hPa, use geopotential height directly:

$$
u_{g,925}=-\frac{g}{f}\frac{\partial Z_{925}}{\partial y},
\qquad
v_{g,925}=\frac{g}{f}\frac{\partial Z_{925}}{\partial x}.
$$

Fit/smooth over a synoptic scale before differentiation. The geostrophic approximation is not expected to represent frictional coastal flow itself; it is a background-forcing predictor.

### E.3 Horizontal convergence

Horizontal divergence is

$$
\delta=\frac{\partial u}{\partial x}+\frac{\partial v}{\partial y},
$$

and define positive convergence as

$$
C=-\delta.
$$

For CERRA, fit affine wind planes over a 25–50 km radius:

$$
u=a_u+b_ux+c_uy,
\qquad
v=a_v+b_vx+c_vy.
$$

Then

$$
\delta=b_u+c_v,
\qquad
C=-(b_u+c_v).
$$

For ERA5, a 75–100 km radius is more appropriate. Report the fitting radius and do not compare derivative magnitudes across grids without scale matching.

### E.4 Relative vorticity from CERRA

CERRA pressure-level $u$ and $v$ are documented as zonal/eastward and meridional/northward. Relative vorticity is

$$
\zeta=\frac{\partial v}{\partial x}-\frac{\partial u}{\partial y},
$$

positive for cyclonic rotation in the Northern Hemisphere.

Because CERRA uses a Lambert conformal conic grid, the safest transparent implementation is:

1. Decode each grid point’s longitude/latitude and verify from metadata that the returned $u,v$ are earth-relative.
2. Crop a box at least 100 km around Dunkerque.
3. Reproject/interpolate $u,v$ to a local metric grid whose $x$ axis is east and $y$ axis is north—for example, an azimuthal-equidistant grid centred at the station—with spacing approximately 5.5 km.
4. Optionally smooth $u,v$ with a documented one-grid-cell Gaussian filter, or use the affine-fit method below.
5. For interior grid points, calculate centred differences:

$$
\left.\frac{\partial v}{\partial x}\right|_{i,j}
\approx\frac{v_{i+1,j}-v_{i-1,j}}{2\Delta x},
$$

$$
\left.\frac{\partial u}{\partial y}\right|_{i,j}
\approx\frac{u_{i,j+1}-u_{i,j-1}}{2\Delta y}.
$$

With $\Delta x,\Delta y$ in metres, $\zeta$ is in s⁻¹. Interpolate the resulting $\zeta$ field to the station or average it over a 25–50 km radius.

The more noise-resistant recommendation for the predictor is an affine fit over a 50–100 km radius:

$$
u=a_u+b_ux+c_uy,
\qquad
v=a_v+b_vx+c_vy,
$$

which gives

$$
\boxed{\zeta=b_v-c_u}.
$$

Use distance weights if desired, save the fit residual/R² as QC, and test radii 50, 75, and 100 km. A smaller radius is noisy; a larger radius smooths mesoscale curvature. Do not use the direct 5.5-km finite-difference value as the only predictor without smoothing.

As an independent check on a latitude–longitude grid, the spherical formula is

$$
\zeta=
\frac{1}{a\cos\phi}
\left[
\frac{\partial v}{\partial\lambda}
-\frac{\partial(u\cos\phi)}{\partial\phi}
\right].
$$

Validation tests should include a uniform wind field $(\zeta\approx0)$, a synthetic solid-body rotation with known sign/magnitude, comparison with ERA5 direct vorticity after smoothing both datasets to the same scale, and visual checks around known cyclones. Relative vorticity is excluded from the rapid HWE experiment precisely because these steps are nontrivial.

## Appendix F: Event-specific derived algorithms and physical basis

### F.1 Sea breeze

Sea breezes arise from differential land–sea heating interacting with the background pressure gradient/wind and boundary-layer mixing; see the review by [Miller et al. (2003)](https://doi.org/10.1029/2003RG000124), Dunkerque observations by [Talbot et al. (2007)](https://doi.org/10.1007/s10546-007-9185-6), and recent idealized work by [Allouche et al. (2023)](https://arxiv.org/abs/2302.03149).

The rapid $\Delta T_{LS}$ is a two-point proxy. For full sensitivity, compare it with the skin contrast, a cross-shore temperature slope, cumulative absorbed solar energy, and background pressure forcing. Because thermal response lags forcing, retain 1-h and 3-h tendencies rather than only simultaneous values.

Do not define a breeze solely as onshore wind. The classifier must combine onshore transition with thermal/solar state and weak-to-moderate synoptic forcing; otherwise ordinary maritime synoptic flow will be a major false-positive source.

### F.2 Fog

Fog requires near-saturation plus a pathway to cooling or moistening, with wind and stability controlling mixing and advection. The local classification used high humidity, small dewpoint depression, and low wind; see [Sokolov et al. (2020)](https://doi.org/10.1175/JTECH-D-19-0120.1). Observational contrasts are discussed by [Goswami and Sarkar (2015)](https://doi.org/10.1007/s00703-015-0384-2), and a fog/low-stratus life-cycle example by [Dupont et al. (2012)](https://doi.org/10.1007/s10546-012-9699-4).

The rapid model intentionally uses $\Delta T_{2m,3h}$ instead of an energy-budget cooling predictor. Later, compare radiation-fog-like episodes characterized by night, weak wind, positive $C_{LW,3h}$, and a stable layer with advective/coastal fog (onshore flow and land–sea thermal/moisture contrast). If enough episodes exist, fog mechanism may become a secondary label; with only about 15–20 episodes, it should remain a diagnostic stratification rather than a new training target.

### F.3 High-wind event

The expert HWE class is defined by high local wind and contains all mechanisms together. Direct $V_{10}$ and $G_{10}$ are therefore essential, while elevated $V_{100}$ and $V_{925}$ represent momentum available above surface drag. $LTS_{925}$ can modulate downward transport. Pressure gradient, geostrophic wind, vorticity, and Lamb/JC indices describe synoptic forcing but are deliberately delayed until the basic CERRA wind pipeline is verified.

Check whether the model detects an episode because $V_{10}$ already exceeds the expert threshold or because upstream/elevated predictors anticipate it. For retrospective reconstruction both are useful; for true forecasting, separate contemporaneous diagnosis from lead-time prediction.

### F.4 Objective front passage ***(to be discussed with the groupe)***

Calculate 850-hPa wet-bulb potential temperature $\theta_w$ using a validated thermodynamic implementation rather than an unverified short approximation. Following objective-front methods such as [Sansom and Catto (2024)](https://doi.org/10.5194/gmd-17-6137-2024), define

$$
G_{\theta_w}=\lVert\nabla\theta_w\rVert
$$

and a thermal-front parameter

$$
TFP=-\nabla G_{\theta_w}\cdot
\frac{\nabla\theta_w}{G_{\theta_w}}.
$$

Algorithm:

1. calculate $\theta_w$ on the 850-hPa synoptic grid;
2. smooth only enough to suppress grid noise, recording the physical scale;
3. calculate $G_{\theta_w}$ and $TFP$;
4. detect connected frontal lines using calibrated gradient/locator thresholds;
5. calculate distance from the station to the closest front,

$$
d_f(t)=\min_{\mathbf x\in\mathcal F(t)}
\lVert\mathbf x-\mathbf x_0\rVert;
$$

6. retain $G_f$ at the nearest front and approach speed

$$
c_f(t)=\frac{d_f(t-3\,\mathrm h)-d_f(t)}{3\ \mathrm h};
$$

7. calibrate thresholds against the expert front labels rather than copying a threshold from another grid.

Use vector wind change

$$
\Delta V_{vec,3h}=
\sqrt{[u(t)-u(t-3h)]^2+[v(t)-v(t-3h)]^2}
$$

instead of subtracting direction angles.

### F.5 Low-level-jet profile ***(to be discussed with the groupe)***

Build each hourly profile from CERRA height-level winds at 15–500 m and pressure-level winds at 950, 925, 900, 875, and 850 hPa. Convert pressure-level geopotential to actual height,

$$
Z_p=\frac{\Phi_p}{g},
\qquad g=9.80665\ \mathrm{m\,s^{-2}},
$$

remove below-ground levels, sort by height, and remove near-duplicate heights. The limitations of model-level spacing and LLJ definitions should be checked against lidar, as emphasized by [Kalverla et al. (2019)](https://doi.org/10.5194/wes-4-193-2019) and [Roots et al. (2025)](https://amt.copernicus.org/articles/18/1269/2025/).

Define the core on the observed/model support, optionally after shape-preserving interpolation to a 25-m vertical grid:

$$
V_c=\max_{100\leq z\leq1500\ \mathrm m}V(z),
$$

with core height $z_c$. Reject/flag a maximum at the upper search boundary because a true decrease above it cannot be verified.

Define

$$
J_{abs}=V_c-
\min_{z_c+200\ \mathrm m\leq z\leq2000\ \mathrm m}V(z),
\qquad
J_{rel}=\frac{J_{abs}}{V_c}.
$$

Suggested reproducible level selection for shear:

- $z_b$: the highest valid level satisfying $z_c-400\ \mathrm m\leq z_b\leq z_c-100\ \mathrm m$;
- $z_a$: the lowest valid level satisfying $z_c+100\ \mathrm m\leq z_a\leq z_c+500\ \mathrm m$;
- if no such level exists, set the corresponding shear missing rather than choosing a very distant level;
- record $z_c-z_b$ and $z_a-z_c$ as QC fields.

Vector-shear magnitudes are

$$
S_{below}=
\frac{\sqrt{(u_c-u_b)^2+(v_c-v_b)^2}}{z_c-z_b},
$$

$$
S_{above}=
\frac{\sqrt{(u_a-u_c)^2+(v_a-v_c)^2}}{z_a-z_c}.
$$

Also retain signed speed shear above the core,

$$
S_{above}^{(V)}=\frac{V_a-V_c}{z_a-z_c},
$$

which should be negative for a clear jet maximum. Thresholds such as $J_{abs}>2\ \mathrm{m\,s^{-1}}$ should not define the supervised target unless they match Pauline’s lidar rule. Keep profile descriptors continuous and validate them against her labels.

## Appendix G: Temporal features, labels, rare classes, and validation

### G.1 Recommended temporal predictors

Use physical history, not the true previous expert class. The latter is unavailable during historical reconstruction or climate-model application and would leak target information.

**Appendix Table G1. Recommended causal temporal predictors by event.**

| Event | Recommended past-looking features |
|---|---|
| Breeze | $\Delta U_{n,1h}$, $\Delta U_{n,3h}$, 3-h growth of $\Delta T_{LS}$, morning mean $U_{n,925}$, and later $H_{SW}$ since sunrise |
| Fog | 3-h mean/max RH, 3-h minimum dewpoint depression, $\Delta T_{2m,3h}$, 3-h mean/max wind, later $C_{LW,3h}$, $R_{6h}$ |
| HWE | $\Delta p_{3h},\Delta p_{6h}$, maximum gust over 3 h, 3-h mean $V_{925}$, and wind-speed growth |
| Front | local 1/3/6-h changes, $d_f(t-3h)$, $c_f$, and trailing precipitation |
| LLJ | profile descriptors at $t-1,t-2$ h, 2-h mean $J_{abs}$, cooling/time since sunset, and physical persistence |

If a sequential event state is later needed, use predicted probabilities in a hidden Markov model, conditional random field, or documented hysteresis rule. Never use the true past label as an ordinary predictor.

### G.2 Conversion of 15-min labels to hourly labels

For each hourly model valid time $t_h$, define

$$
y_h(t_h)=
\max_{\tau\in[t_h-30\,\mathrm{min},\,t_h+30\,\mathrm{min}]}
y_{15}(\tau).
$$

This implements the proposed tolerance: an hourly row is positive if at least one positive expert label occurs in the centred one-hour window. It represents uncertain event boundaries and preserves short events, but it does not create independent episodes and can join gaps shorter than one hour. It is retrospective; a forecasting target cannot use the future half-window.

Store both the tolerant label and alternatives such as majority/any-within-the-exact-hour so sensitivity can be reported. Episode evaluation should allow approximately ±1 h onset/end tolerance.

### G.3 Imbalance and probability calibration ***(to be discussed)***

Use class-weighted loss, balanced batches, or resampling of the other class inside the training fold. Keep the validation/test blocks at natural prevalence. 

### G.4 Ten-fold block validation and paper-compatible reporting

Phase 0 and Phase 1 must use the **10-fold block cross-validation** of [Sokolov et al. (2020)](https://doi.org/10.1175/JTECH-D-19-0120.1). This is not random-row cross-validation. Apply the following fixed procedure:

1. Sort the July 2013–August 2014 rows chronologically and reproduce the paper's division into ten contiguous, non-overlapping blocks. Recover and retain the original cut points if they exist in the project code; otherwise define ten consecutive blocks once and save their exact start/end times before fitting any model.
2. For fold $f$, hold out block $f$ in its entirety and use the other nine blocks for training. Do not move individual rows randomly between blocks.
3. Fit imputation, scaling, feature selection, class weighting/resampling, model parameters, and any probability threshold using training rows only. In particular, resample the dominant *others* class only inside the training part of a fold.
4. Predict every row of the untouched validation block at its natural class prevalence. After ten folds, concatenate the out-of-fold predictions in chronological order; each row then contributes exactly once to the reported confusion matrix.
5. Reuse the same block identifiers for the Phase-0 in-situ reproduction and every Phase-1 CERRA comparison. This makes differences attributable to predictors/models rather than to changing validation samples.

For Phase 0, use the four paper classes, so $K=4$. For each Phase-1 one-versus-others model, use $K=2$. Let $CM_{k,j}$ be the number of rows whose reference class is $k$ and predicted class is $j$; rows are reference classes and columns are predicted classes, matching the paper. Let

$$
r_k=\sum_j CM_{k,j},
\qquad
c_j=\sum_k CM_{k,j},
\qquad
N=\sum_{k,j}CM_{k,j}.
$$

**Appendix Table G2. Paper-compatible classification measures calculated from the pooled out-of-fold confusion matrix.**

| Measure | Symbol | Definition |
|---|---|---|
| Total classification error | $TE$ | $1-\dfrac{\sum_k CM_{k,k}}{N}$ |
| Total classification accuracy | $TA$ | $1-TE$ |
| Omission error of reference class $k$ | $OE_k$ | $1-\dfrac{CM_{k,k}}{r_k}=\dfrac{\sum_{j\ne k}CM_{k,j}}{r_k}$ |
| Producer's accuracy of class $k$ | $PA_k$ | $1-OE_k$ |
| Total omission error | $TOE$ | $\dfrac{1}{K}\sum_{k=1}^{K}OE_k$ |
| Commission error of predicted class $j$ | $CE_j$ | $1-\dfrac{CM_{j,j}}{c_j}=\dfrac{\sum_{k\ne j}CM_{k,j}}{c_j}$ |
| User's accuracy of class $j$ | $UA_j$ | $1-CE_j$ |
| Total commission error | $TCE$ | $\dfrac{1}{K}\sum_{j=1}^{K}CE_j$ |
| Cohen's kappa | $\kappa$ | $\dfrac{P_o-P_e}{1-P_e}$, where $P_o=\dfrac{\sum_kCM_{k,k}}{N}$ and $P_e=\sum_k\dfrac{r_kc_k}{N^2}$ |

For a binary event-versus-others model,

$$
TOE=\frac{1}{2}\left(FNR_{event}+FPR_{other}\right),
$$

so TOE is the balanced error rate. It does not collapse to the deceptively high ordinary accuracy obtained by always predicting *other*. The required Phase-1 outputs for each event are:

- the pooled out-of-fold $2\times2$ confusion matrix, shown as counts and row-normalized percentages;
- $TOE$ calculated from that matrix;
- a two-dimensional decision-boundary plot for the two most informative predictors.

For the boundary plot, select predictors within each training fold. Choose the pair that most frequently occupies the first two positions across the ten training-fold selections, plot the out-of-fold observations in that plane, and either overlay the ten fold-specific boundaries or show a clearly labelled full-data descriptive refit. The descriptive refit must not be used to calculate the confusion matrix or TOE. For Phase 0, also report $TE/TA$, $OE/PA$, $CE/UA$, $TCE$, and $\kappa$ as in the paper.

The later independent experiment should use the small recent labelled period, which remains untouched during Phase 0 and Phase 1. Active learning is not planned because the expert is scarcely available.

## Appendix H: Lamb/Jenkinson–Collison weather types ***(to be discussed with the groupe)***

Lamb weather types are useful Tier-2/Tier-3 descriptors for HWE, fronts, and the synoptic background of breezes. The objective Jenkinson–Collison scheme derives westerly flow $W$, southerly flow $S$, resultant flow

$$
F=\sqrt{W^2+S^2},
$$

total shear vorticity $Z$, and gale index

$$
G_{JC}=\sqrt{F^2+(0.5Z)^2}.
$$

Recommended implementation:

1. calculate the standard North-Sea-centred or a carefully re-centred pressure-point grid from MSLP;
2. validate the implementation against the [CRU Lamb weather-type series](https://crudata.uea.ac.uk/cru/data/lwt/) for overlapping dates;
3. retain continuous $W,S,F,Z,G_{JC}$ plus one-hot categorical LWT;
4. document whether 6-hourly values or a daily 12 UTC type is assigned to hourly rows;
5. test incremental skill because these indices overlap with pressure gradient, geostrophic wind, and vorticity.

See [Jones et al. (2013)](https://doi.org/10.1002/joc.3498) for a long reanalysis-derived LWT series and the [CRU data page](https://crudata.uea.ac.uk/cru/data/lwt/) for definitions/data.

## Appendix I: Approximate pressure-level heights

Pressure is not a fixed geometric height. The values below are orientation values from the International Standard Atmosphere and are useful only for planning level selection. In CERRA or ERA5, calculate the actual geopotential height of a pressure surface from

$$
Z_p=\frac{\Phi_p}{g},
\qquad
g\approx9.80665\ \mathrm{m\,s^{-2}}.
$$

**Appendix Table I1. Approximate standard-atmosphere geopotential heights of selected pressure levels.**

| Pressure level | Approximate height above mean sea level |
|---:|---:|
| 1000 hPa | 110 m |
| 975 hPa | 320 m |
| 950 hPa | 540 m |
| 925 hPa | 760 m |
| 900 hPa | 990 m |
| 875 hPa | 1,220 m |
| 850 hPa | 1,460 m |
| 825 hPa | 1,700 m |
| 800 hPa | 1,950 m |
| 700 hPa | 3,010 m |
| 500 hPa | 5,575 m |
| 300 hPa | 9,165 m |

The 925-hPa surface is therefore often near 0.75 km and the 850-hPa surface near 1.5 km, but both can be displaced substantially by weather and terrain. For the LLJ profile, use the model's actual $Z_p$ and merge only levels that are above the local surface.

## Selected references and official documentation

- [Sokolov et al. (2020), *Automated Classification of Regional Meteorological Events in a Coastal Area Using In Situ Measurements*](https://doi.org/10.1175/JTECH-D-19-0120.1)
- [Miller et al. (2003), *Sea Breeze: Structure, Forecasting, and Impacts*](https://doi.org/10.1029/2003RG000124)
- [Talbot et al. (2007), Dunkerque sea-breeze boundary-layer study](https://doi.org/10.1007/s10546-007-9185-6)
- [Goswami and Sarkar (2015), meteorological contrasts for foggy/non-foggy days](https://doi.org/10.1007/s00703-015-0384-2)
- [Dupont et al. (2012), stratus-fog formation and dissipation](https://doi.org/10.1007/s10546-012-9699-4)
- [Sansom and Catto (2024), objective fronts from ERA5](https://doi.org/10.5194/gmd-17-6137-2024)
- [Kalverla et al. (2019), North Sea LLJs in ERA5 and observations](https://doi.org/10.5194/wes-4-193-2019)
- [Roots et al. (2025), LLJ identification and reanalysis vertical structure](https://amt.copernicus.org/articles/18/1269/2025/)
- [Baas et al. (2009), nocturnal LLJ climatology at Cabauw](https://doi.org/10.1175/2009JAMC1965.1)
- [Bolton (1980), atmospheric thermodynamic formulae](https://doi.org/10.1175/1520-0493(1980)108%3C1046:TCOEPT%3E2.0.CO;2)
- [Reda and Andreas (2004), NREL Solar Position Algorithm](https://doi.org/10.1016/j.solener.2003.12.003)
- [Jones et al. (2013), reanalysis-derived Lamb weather types](https://doi.org/10.1002/joc.3498)
- [CERRA single-level catalogue and variable documentation](https://cds.climate.copernicus.eu/datasets/reanalysis-cerra-single-levels)
- [CERRA pressure-level catalogue](https://cds.climate.copernicus.eu/datasets/reanalysis-cerra-pressure-levels)
- [CERRA height-level catalogue](https://cds.climate.copernicus.eu/datasets/reanalysis-cerra-height-levels)
- [CERRA model-level catalogue](https://cds.climate.copernicus.eu/datasets/reanalysis-cerra-model-levels)
- [ERA5 hourly single-level catalogue](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels)
- [ERA5 hourly pressure-level catalogue](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels)
- [CDS API setup and official request workflow](https://cds.climate.copernicus.eu/how-to-api)
- [Google Earth web map](https://earth.google.com/web/) and [PGC Coordinate Converter](https://applications.pgc.umn.edu/convert/)
