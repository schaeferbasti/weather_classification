"""Names, predictor sets and grids of Phase 3 (Planning.md Section 1.4), in one place.

The predictor lists are copied from Phase 1 / Phase 2 so that Phase 3 only needs pandas + pyarrow to read the
dataset (``src.phase1.predictors`` imports xarray). ``check_predictor_sets`` compares them with the originals.

Naming
------
* **Predictor sets:** ``p1`` (Phase-1 rapid set), ``p2`` (Phase-1 set + all Phase-2 blocks), ``pool`` (all 46).
* **Recipes** (what one scoring task computes, the unit of the cluster jobs):
  ``p1_all``, ``p1_sfs``, ``p2_all``, ``p2_sfs`` (baselines, also used by P3-Threshold),
  ``pool_sfs``, ``pool_ftest``, ``pool_lgbm_gain``, ``pool_lassonet``, ``pool_cdpfn`` (P3-Selection),
  ``p1_tuning`` (P3-Tuning). P3-Full needs no own recipe: it chooses among all of them.
* **Experiments** (rows of the result tables): ``B-P1-all``, ``B-P1-SFS``, ``B-P2-all``, ``B-P2-SFS``,
  ``P3-Threshold/<baseline>``, ``P3-Selection/<method>``, ``P3-Tuning``, ``P3-Full``.
"""
from __future__ import annotations

EVENTS = ("breeze", "fog", "hwe")
TARGET = {event: f"y_{event}" for event in EVENTS}  # tolerant labels, as in Phases 1-2
BLOCKS = tuple(range(1, 11))
N_RESAMPLES = 20
SEED = 0

P1_SETS = {
    "breeze": ["dT_LS", "Un10", "V10", "dUn10_3h", "Un925", "RH2m", "C_L", "S_sun"],
    "fog": ["RH2m", "V10", "C_L", "dT2m_3h", "LTS925", "Un10", "S_sun"],
    "hwe": ["V10", "G10", "V100", "V925", "dp_3h"],
}
P2_SETS = {
    "breeze": P1_SETS["breeze"] + ["dUn10_1h", "dT_LS_3h", "gradn_p", "conv10", "H_SW", "LTS850", "dT_sk"],
    "fog": P1_SETS["fog"] + ["RH2m_max3h", "DTd_min3h", "V10_mean3h", "dV100_10", "C_LW3h", "R6h", "q925",
                             "T2mL_TskS"],
    "hwe": P1_SETS["hwe"] + ["dp_6h", "G10_max3h", "V925_mean3h", "dV925_10", "LTS925", "gradp_syn", "Vg",
                             "zeta850"],
}
POOL = ["dT_LS", "Un10", "V10", "dUn10_3h", "Un925", "RH2m", "C_L", "S_sun", "dT2m_3h", "LTS925", "G10", "V100",
        "V925", "dp_3h", "T2m_L", "T2m_S", "u10", "u925", "T2m", "T925", "p_s", "p_msl", "dT_LS_mean3", "dUn10_1h",
        "dT_LS_3h", "gradn_p", "conv10", "RH2m_max3h", "DTd", "DTd_min3h", "V10_mean3h", "dV100_10", "dp_6h",
        "G10_max3h", "V925_mean3h", "dV925_10", "gradp_syn", "Vg", "H_SW", "LTS850", "dT_sk", "C_LW3h", "R6h",
        "q925", "T2mL_TskS", "zeta850"]


def predictor_set(name: str, event: str) -> list[str]:
    return {"p1": P1_SETS, "p2": P2_SETS}[name][event] if name != "pool" else list(POOL)


# ---------------------------------------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------------------------------------
SFS_SETS = ("p1", "p2", "pool")  # forward selection (TOE, LightGBM proxy) on these sets
RANKERS = ("ftest", "lgbm_gain", "lassonet", "cdpfn")  # SelectArena rankings of the pool
RANKER_CLASSES = {"ftest": "FTestFeatureSelector", "lgbm_gain": "LGBMGainFeatureSelector",
                  "lassonet": "LassoNetFeatureSelector", "cdpfn": "CDPFNFeatureSelector"}
K_GRID = (2, 3, 4, 6, 8, 10, 15, 20, 30, 46)  # number of top-ranked predictors, chosen in the inner loop
N_RANK_DRAWS = 5  # rankings are averaged (mean rank) over this many 1:1 draws of the training rows
SFS_MIN_FEATURES = 2  # as in Phase 1

# ---------------------------------------------------------------------------------------------------------
# Recipes
# ---------------------------------------------------------------------------------------------------------
BASELINE_RECIPES = {"p1_all": "B-P1-all", "p1_sfs": "B-P1-SFS", "p2_all": "B-P2-all", "p2_sfs": "B-P2-SFS"}
SELECTION_RECIPES = ("pool_sfs",) + tuple(f"pool_{r}" for r in RANKERS)
TUNING_RECIPE = "p1_tuning"
RECIPES = tuple(BASELINE_RECIPES) + SELECTION_RECIPES + (TUNING_RECIPE,)
N_TUNING = 20  # random TabArena configurations in addition to the default (SVM: fixed 3 x 3 grid)

# ---------------------------------------------------------------------------------------------------------
# Time-series classifiers (ts_models.py): MiniRocket, KNN-DTW, MOMENT, Mantis
# ---------------------------------------------------------------------------------------------------------
# Decided 2026-12-28: windows of past hours only, 12 h long, channels = the P2 set; run with the recipe p2_all
# (no selection, default hyperparameters), so their rows are B-P2-all / P3-Threshold/B-P2-all, comparable with the
# tabular models.
WINDOW_HOURS = 12
TS_RECIPES = ("p2_all",)


def recipe_features(recipe: str) -> tuple[str, str]:
    """(predictor set, selection method) of a recipe; method "all", "sfs" or a ranker name."""
    if recipe == TUNING_RECIPE:
        return "p1", "all"
    set_name, method = recipe.split("_", 1)
    return set_name, method


def check_predictor_sets(columns) -> None:
    """The copied lists equal the Phase-1/2 definitions and exist in the dataset (needs the full environment)."""
    from src.phase1.predictors import RAPID_SETS
    from src.phase2.run_experiment import predictor_sets

    for event in EVENTS:
        assert P1_SETS[event] == RAPID_SETS[event], event
        assert P2_SETS[event] == predictor_sets(event, columns)[0]["all"], event
    missing = [c for c in POOL if c not in columns]
    assert not missing, missing
    assert all(c in POOL for event in EVENTS for c in P2_SETS[event])
