# Handoff — weather_classification

Notes for the next session: where the project stands, what was done, what is open.
**Update this file at the end of every session** (newest status at the top of "Current status").

Last updated: 2026-12-09

---

## 2026-12-28 time-series models for Phase 3 (code written, NOTHING installed, run or tested)

- User chose MiniRocket, KNN-DTW, MOMENT, Mantis; windows of **past hours only**, **12 h**, channels = **P2 set**,
  recipe `p2_all` (no selection, defaults), own run folder (e.g. `20261228_p3_ts`), same seeds -> paired with
  `20261210_p3`. KNN-DTW: 20 neighbours, distance weights (= TabArena KNN defaults). MOMENT-1-large / Mantis-8M
  frozen; embeddings once per event (GPU, `embed` stage), RBF SVM on top (= our `svm`).
- New: `src/phase3/windows.py`, `ts_models.py`, `embed.py`, `requirements-phase3-ts.txt` (own venv, e.g.
  `~/venvs/tsmodels`; versions to freeze after install). Changed: `settings.py` (WINDOW_HOURS, TS_RECIPES),
  `models.py` (ALL_MODELS, context), `scoring.py`, `run.py` (embed stage, resource `ts`/`ts_gpu`, `collect --with-run`),
  `collect.py`, `cluster.py` (per-resource python/setup), `cluster.example.toml` (`[resources.ts]`, `[resources.ts_gpu]`).
- On calculco, `configs/cluster.toml` needs `[resources.ts]` + `[resources.ts_gpu]` (ts_gpu property:
  `gpumodel='A100' AND host<>'chimay31'`).
- **Local smoke test done (2026-12-28, scratch venv, aeon 1.7.0, Python 3.13):** MiniRocket + KNN-DTW score HWE
  outer 4 with 2 draws (12-16 s; outer ROC AUC 0.995/0.996), embedding-SVM path tested with FAKE random embeddings,
  `tasks` (6 embed + 120 score_ts, 0 selection), OAR dry runs (ts env in the scripts), `collect` on 10 outer blocks.
  Real MOMENT/Mantis NOT run (GPU); their APIs checked in the source: momentfm 0.1.4 `forward(x_enc=, input_mask=)`
  -> `.embeddings` (batch, 1024) OK; mantis-tsfm 1.1.0 `MantisTrainer.transform` (n, c*256) OK.
- momentfm 0.1.4 pins **transformers==4.33.3** -> own venv, preferably Python 3.10/3.11.
- MOMENT normalises every window (RevIN): absolute levels (e.g. RH 98 %) are lost in its embedding. Mantis also
  normalises but feeds patch mean/std back in as scalar tokens, so levels survive.

## 2026-12-15 analysis of Phase 3 `20261210_p3` (first look, nothing written to disk)

- Baselines reproduce Phase 1/2 (e.g. KNN breeze 11.9 vs 11.4, Kumo P2 breeze 26.3 vs 25.3): pipeline OK.
- Inner-loop choices mostly do NOT beat the simple baselines. TOE x100, best baseline vs P3-Full:
  breeze 9.1 (RealMLP/LightGBM P2-all) vs 10.7; fog 16.7 (KNN P1-all) vs 21.8; HWE 2.2 vs 7.0.
- Cause: few independent events. Event *days*: breeze 43, fog 20 (block 6 holds 67 of 155 fog hours), HWE 10
  (all in blocks 3-6). Optimism (outer TOE - inner TOE) grows with the number of candidates: ~0 for baselines,
  P3-Full +2.0 (breeze), +6.8 (fog), +5.6 (HWE).
- Threshold 0.5 is already TOE-optimal after 1:1 training; inner threshold only rescues Kumo (P2 at 0.5 misses
  48 % breeze / 94 % fog hours; inner threshold -> 10.5 / 28.3).
- Selection: lgbm_gain helps breeze (KNN 11.9 -> 9.3, significant; SVM 9.2 = best breeze); SFS is worse
  everywhere; F-test cuts HWE false alarms (~1-2 %). Rankers hurt fog for nonlinear models (ROC AUC down).
- HWE: baselines miss 1 of 54 hours; differences are false alarms only. P3-Full missed 5/16 hours in block 3.
- 2026-12-21 mean-rank analysis (user OK'd; local, from oof.parquet, 500-draw day bootstrap; script only in the
  session scratchpad `rank_p3.py`, not in the repo). No overall winner (max P(best) ~0.6). Per event:
  breeze -> SVM / RealMLP / LightGBM (TOE), KNN (ROC AUC), selection = LGBM gain (P(best) 0.91);
  fog -> linear / KNN, selection = none (P2), SFS or F-test; HWE -> Kumo by ROC AUC (P 0.76-0.93), LightGBM/
  RealMLP/SVM by TOE, selection = F-test (P(best TOE) 0.96). Overall: F-test most robust, "no selection, P2 set"
  equally good; CD-PFN last; SFS last except fog. Per-k curves need the cluster score files (user: later).

## 2026-12-15 16:12 check-jobs: CDS driver restarted, Phase-3 collect

- Phase 3 `20261210_p3`: `status` 0 missing in all stages -> `collect` done (exit 0, ~6 min on the front end):
  `results/phase3/20261210_p3/collect/` (summary, choices, bootstrap, selection_stability .csv, oof.parquet). Not analysed yet.
- CDS chain at 109/300. The driver (pid 615660) hung in its wait loop after both 33892 (~39 h) and 33921 (~6 h)
  ended; its log on `/nfs/data/unprotected` gave I/O errors (cluster problem, per the user). 33892 died with
  exit 135 (SIGBUS) during an 18 GB download on chimay01, same cause; no attempts lost.
- Driver killed and **restarted with the log in `$HOME`**: pid 1464895, `~/cds_driver.log` (the old
  `_state/driver.log` is no longer written). First job 34133 reattaches CDS request d7bf37d7 (hlt_fc1_201306).

## 2026-12-11 16:45 check-jobs: visu2 failures fixed, missing Phase-3 score tasks submitted

- Selection of `20261210_p3` complete (210/210). No-selection scoring ended with 67 failures, all on **visu2**
  (RTX8000, old driver CUDA 12.8): 47 GPU tasks (array 30534) "CUDA is not available" (`gpumodel<>''` also matched
  visu1/2), 20 RealMLP CPU tasks (array 31369) "NVIDIA driver too old" (torch sees the GPU on a CPU job).
  10 RealMLP jobs of 31369 were killed by oardel on 10 Dec 23:11 (not in these notes).
- `configs/cluster.toml` (git-ignored): `[resources.cpu] property = "host NOT IN ('visu1','visu2')"`,
  `[resources.gpu] property = "gpumodel='A100' AND host<>'chimay31'"` (= chimay32/33). `cluster.example.toml` NOT changed.
- `status --write-missing`, then `submit --task-file missing_score_<r>.txt --resource <r>` (only missing tasks,
  incl. the with-selection scoring): arrays **32561** cpu 443 x 4 cores, **33004** cpu_small 630 x 2 cores,
  **33634** gpu 257 x whole A100; all walltime 12 h, job name `p3_20261210_p3`. At submit: 46 cpu running
  (~185 cores, the apparent cap), rest waiting.
- Then: `status`, `collect`. Optionally report chimay31 (GPUs invisible) and visu2 (old driver) to the admins.

## calculco setup (2026-12-10, evening; nothing submitted yet)

- `configs/cluster.toml` created (git-ignored). Phase 3 env = existing `~/venvs/selectarena` (TabArena, AutoGluon
  1.6.4b, pytabkit, varselpfn, sdm; pandas 2.3.3; **lassonet missing** -> only `pool_lassonet` needs it).
  Download env = `~/venvs/weather` (cdsapi, ecmwf-datastores, xarray, netCDF4) via new optional
  `[resources.download] python` (2-line change in `src/download/chain.py`).
- `data/phase3/download` -> symlink to `/nfs/data/unprotected/lisic/bschafer/weather_cds_phase3` ($HOME at 58/100 GB,
  raw CERRA files up to ~25 GB). `chain plan` written there (300 requests); `submit --dry-run` OK.
- Prepared, not submitted: `oar/phase3_kumo_test.oar` (1 Kumo task: breeze, outer 1, p1_all; GPU, 3 h) and
  `oar/check_node_network.oar` (CDS/HF reachable + oarsub from a compute node, 5 min).
- `~/.cdsapirc` now on calculco (mode 600; the user's copy in `configs/` was moved there). CDS login OK.
- Check job 29085: compute nodes reach CDS + Hugging Face, but have **no oarsub/oarstat** -> the self-chaining
  jobs cannot work. New: `chain submit --no-chain` and `oar/cds_driver.sh` (light loop on the FRONT END, nohup,
  submits one download job at a time and waits for it). Driver NOT started yet.
- **GPU gotcha:** `/gpu=1` alone also matches CPU nodes (their `gpu` value is empty); Kumo test 29086 landed on
  chimay07 and failed ("CUDA is not available"). Fixed with `-p "gpumodel<>''"` (A100 nodes chimay31-35) in the test
  script and in `cluster.toml` [resources.gpu]. The Phase-2 Kumo jobs (`oar/phase2_kumo.oar`) ran on chimay01, so
  most likely on CPU. Kumo test resubmitted as 29087.
- **chimay31 GPUs are invisible to jobs** (29087 with /gpu=1/core=4, 29089 with a whole GPU: "No devices found").
  Diagnostic `oar/check_gpu.oar` (29090) on chimay33: GPU visible, torch CUDA OK, no module needed. GPU request now
  `/host=1/gpu=1` + `-p "gpumodel<>'' AND host<>'chimay31'"` (test script + cluster.toml). Possibly report chimay31
  to the admins.
- **Kumo test OK** (29092, chimay33, A100): one task (breeze, outer 1, p1_all, 20 draws x 10 parts) = 100 s, 3 GB RAM,
  output `results/phase3/20261210_kumo_test/scores/...`. ROC AUC per part 0.92-0.97 (outer block 1: 0.921),
  consistent with Phase 2 (0.943). Blocks 4-6 have no breeze. -> The Phase-3 array jobs can be submitted.
- Installed into `~/venvs/selectarena`: lassonet 0.0.22 (+ sortedcontainers) and ConfigSpace 1.2.2 (+ more-itertools;
  TabArena's LightGBM/RealMLP tuning grids need it). Nothing else changed in that venv.
- **Phase 3 SUBMITTED** 2026-12-10 ~19:10, run `20261210_p3` (`results/phase3/20261210_p3/`, logs in `logs/`):
  selection 210 tasks (OAR 29094-29303), score CPU no-selection 1230 (29304-30533), score GPU no-selection 60
  (30534-30593). **Still to submit when the selection is done:** `python -m src.phase3.run submit --run 20261210_p3
  --stage score` (all score tasks; existing outputs are skipped), then `status` / `collect`.
- **Apparent per-user cap ~192 running cores** (inferred: ~1000 cores free, but I stay at 47 x 4 cores + 1, user wsi
  at exactly 192; not confirmed by the admins). User decision (2026-12-10 19:28): **2 cores for linear, KNN, SVM**,
  4 for the rest. Code: new resource `cpu_small` (`SMALL_CLASSIFIERS` in `run.py`, `[resources.cpu_small]` in
  `cluster.toml` + example; falls back to `cpu` if missing). Task files now `score_{cpu,cpu_small,gpu}[_noselection].txt`.
  The 690 waiting linear/KNN/SVM subjobs of array 29304 were deleted (oardel; they show as Error with FRAG_JOB_REQUEST)
  and resubmitted as array **30597** (`p3_20261210_p3`, 2 cores). Array 29304 keeps 540 LightGBM/RealMLP tasks.
  `--stage score` later submits all three resource classes.
- New user-level skill `~/.claude/skills/check-jobs/` (cluster status across all repos).
- **Download driver STARTED** 2026-12-10 18:42 (front end `ritchie`, pid 615660, log
  `data/phase3/download/_state/driver.log`); first job 29088 did 3 requests in 5 min (ERA5 invariants + sl 201306).

## Extra CERRA + ERA5 download for 2013/14 (2026-12-10, code done, NOT started)

- User wants additional CERRA fields and ERA5 for the labelled period only (2013-06-30..2014-09-15), NOT the full
  CERRA period (that would be ~2 years at the old speed; Phase 1+2 took ~3 weeks for 305 requests).
- Code: `src/download/catalogue.py` (streams; names checked against the CDS catalogue + constraints),
  `src/download/chain.py` (plan / status / submit / run / stop). Chained OAR jobs (SLURM via `configs/cluster.toml`):
  each job submits its successor with a dependency, one CDS request at a time, request id saved before waiting
  (reattach instead of resubmit), lock + heartbeat, crop CERRA, split to monthly files like Phases 1-2.
- Plan: 300 requests. ERA5 first (115: local box hourly SL + PL 1000-500 hPa, synoptic box 850 hPa + SL), then CERRA
  (185: height-level T/RH, cloud water/TKE, cloud layers/IWV, fluxes/Tmax/Tmin, height-level wind, PL cloud water,
  PL 1000-500 hPa). CERRA ~1.4 M fields = ~5x Phase 1+2 -> raw files up to ~25 GB (`--max-fields` to lower).
  Cost = 6 x fields; limits CERRA 90k, ERA5 SL 121k, ERA5 PL 60k.
- Tested locally with a fake CDS client only (split identical to Phase-2 files, zip merge, retry, reattach, lock).
  No CDS data request sent; only catalogue/constraints/costing calls.
- Output default `data/phase3/download/{cerra,era5}/`, state in `_state/` (git-ignored). Loading code for the new
  fields is not written yet.
- Open: whether OAR compute nodes have internet (else `run` in tmux on the frontend).

## Phase 3 implementation (2026-12-10, code done, NOTHING run on the cluster yet)

- Code in `src/phase3/` (uncommitted): `settings.py` (names, sets, grids), `models.py` (TabArena/AutoGluon linear,
  KNN, LightGBM, RealMLP, Kumo-Tabular; sklearn SVM), `nested.py` (nested block CV, TOE, inner threshold),
  `selection.py` (SFS with TabArena-LightGBM proxy, SelectArena rankers, per part), `scoring.py` (inner + outer
  scores per configuration), `collect.py` (all choices from inner scores, summary/choices/bootstrap/stability),
  `cluster.py` (OAR array jobs, SLURM alternative), `run.py` (CLI: tasks, submit, status, collect).
- Cluster: `configs/cluster.example.toml` → copy to `configs/cluster.toml` (git-ignored); env from
  `requirements-phase3.txt` (+ NVIDIA sdm for Kumo). 210 selection tasks, 2280 CPU + 270 GPU scoring tasks.
- Smoke-tested locally only on a tiny subsample (935 rows, 2 draws) in a scratch venv: all stages + OAR/SLURM
  dry runs work. Kumo wrapper NOT tested (needs GPU → first cluster task should be a single Kumo task).
- Because of the TabArena implementations, all baselines (B-P1-all etc.) are recomputed in Phase 3; old Phase-1/2
  numbers are not mixed in.
- Not yet done: run on cluster; ROC AUC wording on slides/figure axis still "AUC".

## Phase 3 design (2026-12-10)

- Rule: **all experiments run on the cluster** (Kumo always); prepare code + commands only.
- Nested block CV (Planning.md 1.4). Decisions: predictor pool = all ~45 Phase-2 predictors for every event;
  selection methods SFS (forward, TOE), F-test (ANOVA), LightGBM gain, LassoNet, CD-PFN — reuse the user's code from
  https://github.com/schaeferbasti/SelectArena. Front passage left out of Phase 3.
- Names (use consistently, see Planning.md 1.4): baselines B-P1-all, B-P1-SFS, B-P2-all (exist), B-P2-SFS (to run);
  experiments P3-Threshold (first), P3-Selection, P3-Tuning, P3-Full. Counts experiment moved to Phase 4 (P4-Counts).
  Always write "ROC AUC", never bare "AUC".
- Classifiers in Phase 3: linear, KNN, LightGBM, Kumo + NEW SVM (RBF) and RealMLP (pytabkit); their baselines
  must be run (cluster).
- SFS always uses LightGBM as proxy model (as in SelectArena), for every classifier. So B-P1-SFS exists only for
  LightGBM; rerun for the other five (old Phase-1 run selected with the classifier itself, Kumo with linear).
- **Reminder for early January 2027:** ask the user to think about more CERRA data, ERA5 data and front passage.

## Status (2026-12-10)

- **Station data moved** by the user to `~/Documents/1. Studium/PhD/Weather Classification/Physics/Data/` (no longer in
  ~/Downloads): pass `--station-dir` until the default in `station_hourly.py` is changed. The label xlsx in that
  folder is a different copy (md5 differs, time column fails to parse); the default `PhD/Data/...xlsx` still works.
- **AUC overview**: `run_station_benchmark --save-oof` saves sun/station out-of-fold P(event);
  `plot_overview --metric AUC` -> `results/phase2/overview_all_models_wide_auc.png` (+csv), sun/station oof in
  `results/phase1/20261210_reference_oof/` (TOE identical to the old reference.csv). Kumo NOT in it: its sun/station
  rerun (~2 h) was stopped on request.
- **Kumo diagnosis** (saved oof): breeze P2 "all" AUC 0.943 = others, best-threshold TOE 9.9 vs 25.3 at 0.5 ->
  miscalibrated (median P of events 0.54). Fog: miscalibrated AND lower AUC (0.80-0.82 vs 0.85-0.90).
- **Presentation moved to `Presentation 26:12:10`.** CERRA Phase-1 numbers there are now WITHOUT selection
  (= Phase-2 `base`, identical to 4 decimals); station/sun references stay WITH selection (user's choice, no
  rerun; a no-selection station rerun was made and deleted on request). Tables/figures from existing results in
  `results/phase1/20261210_cerra_no_selection/` (reference_with_kumo.csv, bootstrap, reference_*.png, wide TOE/AUC).
  Fog explanation: RH alone AUC station 0.92 vs CERRA 0.86; 23 % of non-fog hours as humid as 80 % of fog hours
  in CERRA vs 14 % at the station (CERRA humid also without fog).
- Presentation: new slides "Construction des jeux de données", "Protocole expérimental", "Modèles et calcul",
  "Phase 2 : groupe A / B", "Vue d'ensemble : AUC" (30 pages).

## Status (2026-12-09)

- **Label sensitivity (Planning G.2) DONE** for linear/KNN/LightGBM, Phase 1 rapid set + sun/station references:
  `results/phase1/20261209_label_{exact,majority}/` (logs `results/phase1/run_label_*.log`). Exact and majority
  labels are IDENTICAL (286/144/47 event hours vs tolerant 326/155/54): the tolerant rule only adds edge hours.
  TOE changes <= ~4 points; same picture (breeze CERRA 10.5-11.1 < station 12.4-14.5; fog CERRA 18-24 vs station
  12-16; HWE ~equal). Kumo not rerun. Episode evaluation (+-1 h) NOT done.
- **Quick front test** `src/phase2/front_test.py` (uncommitted) -> `results/phase2/20261209_front/`: sun / station /
  CERRA 3-h changes (dT2m, dRH2m, dVvec, dp, R3h) / + theta_e850 gradient (Bolton, 150 km plane fit), its 3-h change,
  zeta850. TOE %: linear 58/19/18/19, KNN 48/20/21/24, LightGBM 49/18/17/17. CERRA = station, spatial adds nothing.
  Only ~7 % of alarms are true (fronts last 1-2 h). d_f / G_f (objective front mask) need a synoptic box -> ERA5.
- Asked the user for the dates + label file of the "recent labelled period" (independent test); proposed writing an
  ERA5 download script (local box + synoptic box) for the cluster. Not started.

## Status (2026-12-06)

- **Kumo Phase 2 DONE on the cluster** (3 folders, one per event, from `~/Downloads/phase2/`) -> merged into
  `results/phase2/20261204_kumo/` (summary.csv, run_<event>.log, added_value_kumo.png redrawn from the merged table).
  Kumo DEGRADES with more predictors: base / all TOE % breeze 11.0 / 25.3, fog 34.3 / 47.4, HWE 2.5 / 2.4; every
  breeze block except skin makes it worse (+1..+4). It raises far fewer alarms (fog all: 14/155 caught).
  Checked locally (scratchpad `kumo_diag.py`, `kumo_diag2.py`, 10 folds, 1 resample): reproduced (breeze 15 -> 26,
  fog 32 -> 47); standardising inputs changes nothing; no dependence on the test batch; LightGBM on the same rows is
  fine (12 / 24). So a Kumo property (~600 in-context rows, 15 predictors), not a pipeline bug.
- Overview figures redrawn with Kumo: `results/phase2/overview_all_models.png` and `_wide.png` (`--wide`, slide version).
- **Presentation 9 Dec** (`~/Documents/1. Studium/PhD/Meetings/Presentation 26:12:09/`): new `CERRA.tex` (9 slides,
  French) included in `Done.tex` (the user has since rewritten the other Done slides), CERRA frames in `ToDo.tex` and
  `Questions.tex`, images in `img/cerra/`. Compiles (24 pages). Backup of the original .tex in the session scratchpad.

## Status (2026-12-04)

- **Overview figure** `results/phase2/overview_all_models.png` (+ `.csv`), script `src/phase2/plot_overview.py`
  (reads reference_with_kumo.csv + Phase-2 summary.csv, `all` set; nothing recomputed). Kumo Phase 2 NOT run:
  started locally, stopped on request, **the user runs it on the cluster**:
  `python -m src.phase2.run_experiment --models kumo --out-dir results/phase2/<date>_kumo`; then redraw with
  `--phase2-runs results/phase2/20261204_1200 results/phase2/<date>_kumo`.
- **Phase-2 result** (`results/phase2/20261204_1200/`, full download, linear/KNN/LightGBM, no selection, run by the
  user 12:00): **no block adds more than ~1 TOE point** for breeze or HWE; most intervals include 0. Few "helps"
  (LightGBM breeze transition/heating/stability ~-0.6..-0.9; HWE vorticity ~-0.2) are not consistent across models;
  66 comparisons -> ~3 expected by chance. Fog: moisture aloft (q925) makes it WORSE in all 3 models (+2..+4).
  Fog gap to the station (13-16 % vs 16-25 %) is not closed. Git: squashed into `main` (`1cc9ea9`, `20298ba`),
  branches `cerra-phase1-pipeline` and `phase0-sokolov-knn-port` deleted; no Claude co-author in commits.
- **Phase-2 download running** (user), files land directly in `data/phase2/` (now the default `DEFAULT_PHASE2_DIR`).
  At 12:00: accum 48/48, pl2 an/fc1 complete, fc2 11/16, **skt_an 0/16** (probably last; if the request fails,
  skin temperature as analysis may not exist -> dT_sk / T2mL_TskS would need another source).
- Real files match the code: short names ssr/str/tp/skt (accum, J m-2 / kg m-2), t/u/v/r, dimension
  `pressure_level` [925, 850], u/v flag 1. One-month probe (Oct 2013, scratchpad `probe_phase2_real.py`):
  no negative solar increments, net solar 0 at night, noon peak 218 W/m2, r = 0.83 with station SolarRad;
  rain 140 mm vs station 99; LTS850 mean 6.5 K; q925 3-11 g/kg; zeta850 sd 5e-5/s; T925 of pl2 = Phase-1 pl925.
  12 rain increments of about -5e-4 mm (GRIB packing) -> build check now counts only < -0.01 mm.
- Group A built on real data -> `data/phase2/cerra_dataset_phase1_fields/` (8 s, no missing values, Phase-1
  columns identical). Extremes checked: dUn10_1h 18 m/s = cold front 4 Nov 2013 09 UTC; Vg 50 m/s = storm 24 Dec 2013.
- **When the download is complete:** `python -m src.phase2.build_dataset --phase0-data-dir
  ~/Downloads/Physics/Data/EventsFromLocalMeteo_2020`, then `python -m src.phase2.run_experiment` (linear, KNN,
  LightGBM; ~10 min), optionally `--models kumo` (~22 sets x 20 resamples, several hours).

## Status (2026-11-30)

- **Phase-1 download COMPLETE** (done on the cluster). 193 files (480 MB) copied from `~/Downloads/cerra/` to
  `data/phase1/cerra_rapid/` (checksums identical; `*.nc` under `data/` is git-ignored). New defaults in
  `config.py`: `DEFAULT_LOCAL_DIR` = `data/phase1/cerra_rapid`, `DEFAULT_PHASE2_DIR` = `data/phase2/cerra_phase2`.
- **Phase-1 dataset built** -> `data/phase1/cerra_dataset/` (8 s): 10608 h, no missing values, 326 / 155 / 54
  event hours. Full period vs station: T2m r = 0.97 (bias -0.96 K), RH r = 0.83, V10 r = 0.82 (-0.33 m/s),
  p_s r = 0.999. User chose to run the experiments on the laptop.
- **FIRST REAL PHASE-1 RESULT** `results/phase1/20261130_1115/` (linear/KNN/LightGBM, 20 resamples, ~5 min) +
  `reference_<model>.png` there (`run_station_benchmark --cerra-run`). TOE % sun / station / CERRA (rapid set):
  linear breeze 24/15/11, fog 42/13/24, HWE 42/3/3; KNN 25/13/11, 43/14/20, 52/3/3; LightGBM 26/13/12,
  45/16/22, 44/2/4. Breeze: CERRA better than station (land-sea contrast?). Fog: CERRA halfway. HWE: equal.
  Day bootstrap of CERRA - station (2000 draws, paired, `cerra_vs_references_bootstrap.csv` in the run folder;
  script in the session scratchpad `cerra_vs_station_bootstrap.py`), points [95 %]: breeze linear -3.8 [-7.2, -0.6]
  (better), KNN -1.7 [-4.0, +0.8], LightGBM -1.7 [-5.3, +2.0] (not clear); fog +10.3 [+4.6, +15.5], +5.4
  [-0.6, +12.8], +5.9 [+0.2, +13.0] (worse); HWE +0.2, +0.1, +1.8 (all include 0 = equal). CERRA beats sun
  everywhere (all intervals far below 0). User said NO Phase 2 for now (30 Nov).
- **Kumo on CERRA DONE** (`results/phase1/20261130_1129_kumo/`, 1 h 50 + 1 h 45 for the references, selection
  with linear): sun / station / CERRA TOE %: breeze 25/12/11, fog 41/14/31, HWE 45/3/3. Fog rapid is poor
  (direct set 21 %). No bootstrap for Kumo (would need another ~2 h station run).
- Fog check: the linear selection drops RH2m in folds 1, 4, 5 (Kumo inherits it). Without selection (`--fs none`,
  rapid, fog): linear 23.4 (same), KNN 16.4 (was 19.8), LightGBM 24.9 (was 21.7) -> selection is not the main
  reason; fog stays the weak event (station 13-16 %).

## Status (2026-11-24)

- **Kumo station reference done** (user ran it, 23 Nov 11:24): sun / station TOE in % for breeze, fog, HWE:
  25/12, 41/14, 45/3. In `reference.csv` together with the other three classifiers.
- **New combined figure** `reference_all_models.png` (uncommitted code in `src/phase1/run_station_benchmark.py`):
  one panel per event, one line per classifier, so each comparison still stays within one classifier. Written
  automatically when more than one model is in the table. New flag `--from-csv <reference.csv>` redraws all figures
  without recomputing (Kumo takes ~2 h). Per-model figures pixel-identical to the old code on the same CSV.

## Status (2026-11-23)

- **Repository refactored per phase (uncommitted, all with `git mv`).** Layout in README "Repository layout":
  `src/common/` (CERRA download/loading/collocation/labels, classifiers, `binary_experiment.py` = old
  `model_eval/phase1.py`, `eval_utils.py`, `sokolov_meteo.py`, new `paths.py`, new `bootstrap.py`),
  `src/phase0/` (`run_pipeline.py`, `feature_selection/`), `src/phase1/` (`build_dataset.py` = old
  `build_cerra_dataset.py`, `run_experiment.py` = old `run_phase1.py`, `predictors.py`, `station_hourly.py`,
  `run_station_benchmark.py`, `run_transfer_check.py`), `src/phase2/`. Data: `data/phase<N>/`, old tracked files in
  `data/legacy/`. Results: `results/phase0/` (old KNN results), `results/phase1/station_benchmark/`.
  - Verified: byte-identical outputs before/after the moves (Phase-0 quick run, Phase-1 full and partial build of
    the fake campaign, run_experiment, station benchmark, transfer check), also after the later loader/build edits.
  - The cluster copy of `download.py` is independent (user said 23 Nov), so the module path could change.
  - Paths in the history sections below are the OLD ones.
- **Phase 2 code written and tested (uncommitted), waiting for data.**
  - `src/phase2/physics.py`: humidity, θ, plane fits, geostrophic wind, de-accumulation, trailing sums, sunrise,
    heating since sunrise. 28/28 known-answer checks.
  - `src/phase2/predictors.py`: group A (15 columns from Phase-1 fields), group B (8 columns from Phase-2 fields).
    22/22 checks on the 2 real test days + synthetic Phase-2 files: vorticity of a solid-body rotation exact also
    with grid-relative winds, de-accumulation, H_SW, LTS850, q925; DTd vs station r = 0.97; gradn_p vs transect
    r = 0.90; geostrophic direction within 12° of the 925-hPa wind (median).
  - `src/phase2/build_dataset.py` (`--without-phase2-download`, `--end`) and `src/phase2/run_experiment.py`
    (base / +block / all, paired day bootstrap, `added_value_<model>.png`). Tested end to end on the fake campaign:
    Phase-1 columns equal to the Phase-1 build (to 1e-11, the whole crop is loaded), partial build = full build cut.
  - Design decision: **no feature selection in Phase 2 by default** (`--fs none`): with selection, a constant
    column changed fog TOE by 0.3 points (greedy path change); without, exactly 0.
  - Tests live in the session scratchpad only (`phase2_draft/test_physics.py`, `test_phase2_predictors.py`,
    `make_phase2_files.py`).
  - Unknown until the first real Phase-2 file: GRIB short names (aliases in `loading.VARIABLE_NAMES`), the level
    dimension name (handled by `select_level`), whether skin temperature analysis exists. Test with one month first.
- **Next for Phase 2:** once Phase-1 data reach Dec 2013, `python -m src.phase2.build_dataset --phase0-data-dir ...
  --without-phase2-download --end 2013-12-31` and `python -m src.phase2.run_experiment --dataset
  data/phase2/cerra_dataset_until_20131231_phase1_fields/dataset.parquet` give a first look at group A.

## Status (2026-11-22, 22:06)

- **Branch:** `cerra-phase1-pipeline`; the user committed and pushed the fixes in `d0409ae` "minor fix" (22 Nov).
  Committed and pushed by the user: `58de3a4` (reference figure), `7243b03` (station coordinate, LightGBM/Kumo in
  the benchmark, partial builds with `--end`, G.4 reporting: each hour once, counts + row %).
  **Uncommitted:** `download.py --phase 2` (112 requests -> `<Data>/cerra_phase2`: skin temperature, net
  solar/thermal + precipitation at +1..+3 h, T/u/v/RH at 850+925 hPa; names checked in the CDS catalogue, no test
  request yet; for the cluster agent to run after the Phase-1 download).
- **The user takes the Phase-1 decisions themselves (22 Nov), no need to ask Arnaud for these:**
  1. Station = anemometer 51.04902 N, 2.36448 E (`STATION` in config, done). Lidar 51.03532 N, 2.36783 E. Per
     Gengembre (2018) 1.4.4.3 T/RH/p/radiation/rain come from the MREI roof (lidar site), wind from the anemometer
     on a ~10 m mast. Both sites -> same pure land cell (5.5 / 4.3 km). Coast points unchanged.
  2. Success criterion: OPEN. The user asked what a climatology baseline is; recommended keeping sun only.
     Tested out of fold (breeze/fog/HWE): threshold 0.5 -> 50 % (the reason the plan omits it); threshold = event
     frequency, by hour 26/43/51 %, by month+hour 25/55/43 % (21 % of test hours have no training example).
  3. Classifiers: all four (linear, KNN, LightGBM, Kumo). Kumo station reference NOT run yet (up to ~2 h):
     `python -m src.phase1.run_station_benchmark --models linear knn lightgbm kumo`.
- **Full download RUNNING on the user's other cluster since 22 Nov 11:58 local.** Do NOT start a download or send
  any CDS request from the laptop meanwhile. Cluster progress is visible read-only via the CDS jobs API.
  - 20:58: invariant + 2 requests done in 8 h, the 3rd queued. ~4 h/request -> ~32 days for the rest (2 samples;
    the earlier 1-11 day estimate was too optimistic).
  - Options proposed, not decided: (a) `--start 2013-07-01` saves the 9 remaining buffer-day requests (only the
    first hours get NaN, no events there); (b) quarterly requests with all leads: 42 requests in total, all within
    cost limits, but needs code changes, a layout test (not in parallel) and ~20 GB temporary disk.
- **Earlier prototypes, secondary analyses (22 Nov, session scratchpad `tests/bench_compute.py` + `bench_plots.py`, 6 prototype figures in
  `figs/`; not in the repo).** Full hours, Phase-1 code, bagged TOE, better of linear/KNN (do not quote as a comparison):
  - sun only 0.244 / 0.419 / 0.425; one key variable (onshore wind / RH / wind speed) 0.175 / 0.164 / 0.029;
    **rapid-set analogue 0.128 / 0.126 / 0.030 (best benchmark)**; all 13 selected 0.132 / 0.141 / 0.056.
  - HWE "selection worse than wind speed alone" is NOT significant (day bootstrap of the difference includes 0).
  - Threshold 0.5: 13 / 8 / 11 % true alarms, 259 / 246 / 94 alarm days vs 43 / 20 / 10 event days (linear analogue).
    In-fold threshold (max kappa): 34 / 37 / 51 % true but catches 42 / 34 / 70 % (was 88 / 90 / 98), TOE doubles or
    worse. So threshold tuning is a trade-off, not a fix: report both, criterion to agree with Arnaud.
  - Resampling intervals of `run_phase1` ignore sampling uncertainty; bootstrap over days is much wider.
- **Reference figure, IN THE REPO (the framing the user understood):** per classifier, sun only = baseline, station
  rapid-set analogue = benchmark, CERRA = question. Never mix classifiers within a comparison; linear is the main figure.
  - `python -m src.phase1.run_station_benchmark [--cerra-run results/phase1/<run>]` -> `reference_<model>.png`, `reference.csv`.
  - **Current numbers** (10608 h, 20 resamples), sun / station in % for breeze, fog, HWE: linear 24/15, 42/13, 42/3;
    KNN 25/13, 43/14, 52/3; LightGBM 26/13, 45/16, 44/2. They replace the prototype numbers below (10606 h, 10 resamples).
  - `python -m src.phase1.run_transfer_check`: station-trained model on the 2 CERRA days (no events): same decision in
    142/144 cases, 2 fog false alarms at analysis hours (03, 06 UTC).
  - **When is a partial result meaningful?** (station data cut at the same date, linear, sun / station in %):
    49 files (to Sep 2013) breeze 27/26 = NOT informative (the user was first told it would be);
    61 files (to Oct) breeze 27/23, fog 41/14; 85 files (to Dec) 22/17, 44/10, HWE 46/3 = first useful look at all
    three, ~6 Dec at 4 h/request; 133 files (to Apr 2014) 23/14, 45/12, 45/3; 193 files = the result.
- **CERRA test download DONE (13/13, 1-2 Oct 2013)** in `~/Documents/1. Studium/PhD/Data/cerra_test/`
  (last file 00:22 on 22 Nov).
- **Interpolation verified on the 2 test days (22 Nov), 49/49 checks pass** (after the restart fix):
  - independent Lambert projection (user guide 5.1.5): crop indices, bilinear weights, cell choice, rotation angle;
  - all predictors except `dT_LS_mean3` recomputed from the raw files; a separate full-Europe file of 1 Oct
    gives identical cropped values; hourly labels match a brute-force loop (326 / 155 / 54);
  - station observations: no time shift (best lag 0 for T, RH, p, sun), T r=0.98, RH r=0.97;
  - rehearsal with the 2 days repeated over the campaign (193 files): 10608 h, no gaps, all 4 classifiers run
    (Kumo: only HWE/rapid, 1 resample). The tutorial notebook runs.
  - Scripts are in the session scratchpad only (`tests/`), not in the repo.
- **Findings of these tests (no code changed):**
  1. Station cell: on these 2 days the pure land cell is worse than bilinear against the station: wind bias
     -0.85 vs +0.02 m/s (RMSE 1.22 vs 0.83), T RMSE 0.90 vs 0.73. Only 2 days, confirm on the full period.
  2. 3-hourly sawtooth from stitching analyses and forecasts: mean 1-h RH step 5.7 % into analysis hours vs
     2.6-3.6 % otherwise (station 1.9-2.5); T 1.11 vs 0.72-0.79 K. 3 h differences always compare equal leads.
  3. **Sun-only baseline** (real sun, real labels): TOE breeze 0.245, fog 0.419, HWE 0.426 (linear), kappa
     0.11 / 0.01 / 0.00. Report it next to every CERRA result; TOE alone looks good without any weather.
  4. A missing monthly file was silent in `build_dataset`. FIXED 22 Nov: the build stops and lists the
     incomplete months; `--end 2013-12-31` builds only complete months into `data/phase1/cerra_dataset_until_20131231/`
     (tested: identical to the full build cut at that date, also with files of a later month present).
  5. xarray/netCDF4 in this env gives HDF errors or segfaults if one file is open twice at the same time.
     The pipeline does not do this (50/50 fresh runs OK); in notebooks use `with xr.open_dataset(...)`.
  6. Wind direction is true-north (user guide). 925 hPa u/v being grid-relative is NOT proven: the GRIB flag
     is 1 on every variable and the guide says zonal/meridional; the CARRA docs say grid-relative.
     If wrong: Un925 off by 0.30 m/s on average (max 0.57), V925 unaffected.
- **Correction to the 21 Nov note:** the `si100` alias added to `loading.py` was NOT needed. The loader already
  matched GRIB_shortName `ws` (tested with the old aliases). The edit is a harmless fallback; keep or revert.
- **Full CERRA download, key numbers.** 193 requests.
  - Monthly requests are within CDS limits (largest cost 10416 of 90000, checked with the costing endpoint).
  - About 314 GB transfer (extrapolated from the test), up to ~3.3 GB per raw file, deleted after cropping;
    ~0.6 GB kept. 217 GB free on the laptop, enough because only one raw file is kept at a time.
  - Queue wait of the 13 test jobs: median 5 min, mean 83 min, max 8.3 h. Sequentially: 1 day if lucky,
    ~11 days at the mean, plus processing and transfer. An always-on machine is preferable.
  - Restart bug **FIXED 22 Nov** (`d0409ae`): `download.py` retrieves to `*_raw.nc.part` and renames afterwards.
    Tested with an interrupted transfer and with the real CDS client.
  - **The user starts the download themselves** (said 22 Nov): `nohup caffeinate -i python -u -m
    src.common.cerra.download >> ~/cerra_download.log 2>&1 &`. Check with `pgrep -fl cerra.download`,
    the log and the file count in `cerra_rapid/` before doing anything; do not start a second one.
- **Where to run (asked 22 Nov, 11:00; user chose the laptop):** the cluster is down for an unknown time and the
  other cluster is not for this project. Recommended: the laptop (M4 Pro, 24 GB, enough for all of Phase 1) or
  any always-on lab PC; run the full period directly (no pilot); check July 2013 once 25 files are done.
  - **CDS policy since 22 Oct 2026** (forum.ecmwf.int/t/15481): requests **sequential only, no parallel or large
    batches**, accounts get suspended. Never run two downloads (also not on two machines). Killing the script
    leaves its job queued: delete it at cds.climate.copernicus.eu/requests before restarting.
  - Possible later reduction, untested: all leads in one request (193 -> 113 requests; cost within limits,
    needs a check of the file layout in `loading.py`).

### Next steps
1. First look at ~85 files (to Dec 2013, ~6 Dec): copy the files, `src.phase1.build_dataset ... --end 2013-12-31`,
   `src.phase1.run_experiment --dataset data/phase1/cerra_dataset_until_20131231/dataset.parquet`, then `src.phase1.run_station_benchmark --cerra-run`.
2. Start the full download into the default folder `<Data>/cerra_rapid/` (never put test files there — files
   are named per month, a 2-day test file would count as the whole month).
3. When it is complete: `python -m src.phase1.build_dataset --phase0-data-dir ~/Downloads/Physics/Data/EventsFromLocalMeteo_2020`,
   check `data/phase1/cerra_dataset/cells_map.png`, `cells_qc.csv`, missing values, event counts
   (expected ≈ 326 breeze, 155 fog, 54 HWE hours with the tolerant labels).
4. Run the experiment: `python -m src.phase1.run_experiment --models linear knn lightgbm` and
   `python -m src.phase1.run_experiment --models kumo --fs-model linear` (~2 h).
5. Add CERRA to the reference figure: `python -m src.phase1.run_station_benchmark --cerra-run results/phase1/<timestamp>`
   (same `--events` / `--models` as the run if it has fewer).
6. Commit the open changes when the user asks (experiment code is already in `03cb28d`).

### Open questions for Arnaud
- Is `DIRECT_SETS` (in `predictors.py`) the right definition of "downloaded direct CERRA fields only"?
  It contains wind components (`u10`, `Un10`), which are computed from speed/direction.
- **Station cell rule** (location is decided): the plan's pure land cell (kept) had wind bias -0.85 m/s on the 2 test
  days, bilinear -0.18 m/s at the anemometer. Recheck on the full period.
- Is the analysis/forecast sawtooth acceptable (finding 2)? Are 925 hPa u/v grid-relative (finding 6)?
- Imbalance handling (Planning G.3 "to be discussed"): now balanced resampling of "others".

---

## The project in short

Source plan: `docs/Planning.md` in this repo, the working copy since 2026-12-10; edit only this one.
(Older copies, not updated any more: `~/Documents/1. Studium/PhD/Weather Classification/Planning.md` (Version 5) and
`climate_event_predictors_cerra_era5_v6_AS.md` in the data-foundry repo.)

**Goal:** classify local weather events at Dunkerque — sea breeze, fog, high-wind event (HWE), later front
passage and low-level jet — from reanalysis data (CERRA, later ERA5) instead of in-situ measurements, and
later apply the classifiers to climate models (CMIP6, separate document).

Starting point: Sokolov et al. (2020), JTECH 37, doi:10.1175/JTECH-D-19-0120.1 — classification from 15-min
station data (July 2013 – Sept 2014, 42 431 rows, expert labels).

| Milestone | Content | Status |
|---|---|---|
| M0 | Reproduce Sokolov et al. (KNN), save CV blocks | **done** (only KNN; other paper classifiers not ported) |
| M1 | CDS access, fixed points, CERRA download | code done, CDS set up, test download nearly done, full download open |
| M2 | Hourly CERRA dataset: 14 rapid predictors, hourly labels, blocks | code done, tested on synthetic data |
| M3 | Phase-1 experiment, Planning 1.3 steps 5–9 | code done, tested on synthetic data, waiting for data |
| M4 | Phase 2: accumulated/spatial predictors, fronts, LLJ | open |
| M5 | ERA5 robustness, independent test on the recent labelled period | open |
| M6 | Long reconstruction, CMIP6 transfer | open |

Rules from the plan that the code follows: 10 **contiguous chronological blocks** (never random rows);
selection, scaling, imputation and resampling **inside the training folds**; test blocks at natural
prevalence; TOE (= balanced error for binary tasks) as the main measure.

---

## What was done (chronological)

### 1. Phase 0 — reproduction of Sokolov et al. (KNN)  → `src/run_pipeline.py`
Done before 2026-11-20 (results from 2026-10-23 in `results/`), committed on 2026-11-20 (`7670d55`).
- Python port of the MATLAB KNN code; `docs/sokolov_knn_port.md` lists 16 differences/bugs of the earlier
  code (e.g. the old selection kept the *worst* feature, random split instead of block CV, no scaling).
- Reproduces paper Tables 4–7 within resampling noise (Table 4: TOE 0.162 vs 0.159, κ 0.724 vs 0.723;
  Table 6: identical sequence).
- Data: `MeteoUSAClassified20130707_20140915_PlusFrontsPassage.mat` in
  `~/Downloads/Physics/Data/EventsFromLocalMeteo_2020/`.

### 2. CERRA code moved from the data-foundry repo  → `src/data_loading/cerra/`
The first CERRA work was in `~/Programming/ULCO/Autogluon/data-foundry/datasets/meteorology/cerra/`
(untracked notebooks; `cerra_extended_rapid.ipynb` = the real Phase-1 work). It was ported into modules,
without the data-foundry wrappers (they shuffled rows and used random IID splits).

| File | Content |
|---|---|
| `config.py` | period, points x_c (51.058333, 2.366667), x_L (50.875, 2.366667), x_S (51.15, 2.366667), m ≥ 0.8 / ≤ 0.2, crop box 50–52°N 1–4°E |
| `download.py` | CDS requests per month: `sl` (an, fc1, fc2), `gust` (fc1–3), `pl925` (an, fc1, fc2), `hl100` (an, fc1, fc2), `invariant`; crop + delete raw; `--dry-run` |
| `loading.py` | open cropped files, stack analysis/leads into hourly series (`lead_hour` kept) |
| `collocation.py` | nearest pure land/sea cell, bilinear weights (curvilinear grid), grid rotation, QC table, map |
| `predictors.py` | the 14 rapid predictors, `RAPID_SETS`, `DIRECT_SETS`, `FEATURE_COLUMNS` |
| `labels.py` | 15-min labels → hourly: tolerant (±30 min, main), exact, majority |
| `src/build_cerra_dataset.py` | runs everything → `data/cerra_phase1/dataset.parquet` (+ `cells_qc.csv`, `block_edges.csv`, `cells_map.png`) |
| `src/model_eval/eval_utils.py` | new `time_block_edges`, `assign_time_blocks` (Phase-0 blocks for hourly rows) |
| `notebooks/cerra_interpolation_tutorial.ipynb` | worked example of grid → point |

Facts checked on the way:
- The label file `~/Documents/1. Studium/PhD/Data/matrice_cluster_usa_AS_PlusFronts.xlsx` has the **same
  time stamps and labels as the .mat file** (no 1-day shift — that was only in the old `data/matrice_cluster_*.parquet`).
  Its rows are **not chronological** → sorted in `labels.py`. Front flags overlap with fog/HWE in a few rows.
- Phase-0 blocks (42 427 rows after NaN removal) start: 2013-07-01, 08-14, 09-27, 11-10, 12-24, 2014-02-06,
  03-23, 05-06, 06-19, 08-02.
- Hourly label counts on the full campaign: exact 286 / 144 / 47, tolerant 326 / 155 / 54 (breeze / fog / HWE).

### 3. Environment and CDS access
- Conda env **`weather_classification`** (Python 3.13): see `requirements.txt` (pandas 3.1, xarray, netCDF4,
  pvlib, cdsapi, pyarrow, lightgbm, torch 2.15, NVIDIA `sdm` pinned commit 98f61289, installed with `--no-deps`).
  Phase-0 loading works under pandas 3; a full Phase-0 rerun under pandas 3 was **not** done.
- `~/.cdsapirc` created (mode 600). CERRA licences accepted. The token was pasted in the chat on 2026-11-20 →
  consider regenerating it on the CDS profile page.

### 4. Real CERRA files checked (test download)
- Variables/units as expected: t2m K, r2 %, si10 m/s, wdir10 "Degree true", sp/msl Pa, lcc %, lsm 0–1, orog m.
- Cropped files 43 × 41 cells (crop offset y0=536, x0=444), ~0.4 MB each → full download small on disk.
- Hourly stacking works (48 h, no gaps). Gust at analysis hours comes from lead +3 h (first hour of the
  period is NaN — the full download has a buffer day for that).
- 925-hPa u/v are **assumed** grid-relative (`GRIB_uvRelativeToGrid = 1`, not conclusive: see finding 6 in the
  status) → rotated to east/north (4.34° at Dunkerque).
- Cell selection on the real mask: land point 2.4 km, sea point 2.2 km from target (pure cells);
  station land cell 6.5 km (see open questions).

### 5. Phase-1 experiment (Planning 1.3 steps 5–9)  → `src/run_phase1.py`
| File | Content |
|---|---|
| `src/model_eval/classifiers.py` | `linear` (L2 logistic regression), `knn` (k=15, capped), `lightgbm`, `kumo` (NVIDIA Kumo-Tabular, pretrained in-context learner via `sdm`) |
| `src/model_eval/phase1.py` | resampling, in-fold forward selection, block CV, measures, decision-boundary plot |
| `src/run_phase1.py` | CLI over events × sets (rapid/direct) × models → `results/phase1/<timestamp>/` |

Design:
- Outer CV = the `block` column (Phase-0 blocks). Per training fold: forward selection (inner
  leave-one-block-out CV, minimises TOE, stops when TOE stops decreasing, ties → earlier feature), then
  `--n-resamples` (default 20) draws of "others" = all events + `--others-ratio` (default 1 = balanced) × others.
- Per resample: pooled out-of-fold 2×2 matrix → TOE, TCE, κ, TE/TA, OE/PA, CE/UA; summary = mean and
  2.5/97.5 % over resamples, summed matrix (as Phase 0) and a bagged matrix (mean probability).
  (22 Nov: reporting changed to G.4, every hour once; the summed matrix is gone.)
- Step 9: pair most often in the first two selection positions; ten fold-specific boundaries (each fitted on
  its own training rows, two predictors only); grid 120² (50² for Kumo).
- Defaults chosen without Arnaud: KNN k=15 (not 49: balanced HWE training folds have ~100 rows),
  threshold 0.5, LightGBM 200 trees / 15 leaves, Kumo large with 8 estimators on CPU.

Tested on a synthetic dataset (real hours, labels, blocks; planted signal): selection finds the planted
predictors; rapid beats direct for breeze as expected. Runtime (Mac CPU): linear+knn+lightgbm ≈ 4 min with
3 resamples; Kumo ≈ 1 min per resample per event×set (Kumo weights already in `~/.cache/huggingface`);
Kumo plot ≈ 1.5 min. Selection with Kumo itself is far too slow → use `--fs-model linear` or `lightgbm`.

---

## Useful locations
| What | Where |
|---|---|
| Plan | `docs/Planning.md` (working copy; old copy in `~/Documents/1. Studium/PhD/Weather Classification/`) |
| Label file | `~/Documents/1. Studium/PhD/Data/matrice_cluster_usa_AS_PlusFronts.xlsx` |
| Phase-0 .mat | `~/Downloads/Physics/Data/EventsFromLocalMeteo_2020/` |
| CERRA full download target | `~/Documents/1. Studium/PhD/Data/cerra_rapid/` (empty) |
| CERRA test files | `~/Documents/1. Studium/PhD/Data/cerra_test/` |
| One-day full-Europe CERRA file (old) | `~/Documents/1. Studium/PhD/Data/cerra_surface_01_10_13.nc` |
| Old CERRA notebooks | `~/Programming/ULCO/Autogluon/data-foundry/datasets/meteorology/cerra/` |
| Kumo usage elsewhere | `~/Programming/ULCO/prior_for_tabfs/utils/fs/kumo_fs.py` |

## Leftovers / housekeeping
- `data/matrice_cluster_*.parquet` and `data/cerra.parquet` (old, superseded) are still tracked.
- `backup_before_sokolov_port/` and `data/selected_features_list.txt` were committed in `4f06269`.
- `phase0-sokolov-knn-port` shows `[origin/...: gone]` (remote branch deleted, maybe merged on GitHub;
  local `main` was not pulled since).
- Add `.DS_Store` and `.idea/` to `.gitignore`.
