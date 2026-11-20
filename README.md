# Extrem Weather Event Classification using Feature Selection

This repository contains the code of an pipeline and its components to classify extrem weather events using Feature Selection.

## Reproducing the KNN part of Sokolov et al. (2020)

Python port of the KNN branch of `FindOptimalSequence_PlusSmooth_MyCV_20190501.m`
(Sokolov, Dmitriev, Gengembre & Delbarre, *JTECH* 37, 2020, doi:10.1175/JTECH-D-19-0120.1).
It reads the same `.mat` files as the MATLAB code
(`MeteoUSAClassified20130707_20140915_PlusFrontsPassage.mat`, and
`LidarData_InterpDatesUSA_20171208.mat` for the lidar preset).

```bash
# from the repository root
python -m src.run_pipeline --preset table4 --data-dir ~/Downloads/EventsFromLocalMeteo_2020_executable
python -m src.run_pipeline --preset table6        # METEO + 2-h means (paper Table 6/7)
python -m src.run_pipeline --preset matlab_out    # settings of the shipped MATLAB script (+ lidar EOFs)
python -m src.run_pipeline --preset table4 --method sokolov_fig2   # aggregation as drawn in paper Fig. 2
```

If `--data-dir` is omitted, `data/` and `~/Downloads/EventsFromLocalMeteo_2020_executable` are tried.
Results (log, selected sequence as CSV, Table 5/7-style intervals as JSON) go to `results/`.

| Module | What it mirrors |
|---|---|
| `src/data_loading/sokolov_meteo.py` | predictor construction (U/V wind, `smooth(x,9,'moving')` 2-h means, lidar date filter + EOFs, event merging) |
| `src/model_eval/eval_utils.py` | `fitcknn` (K=49, standardized, MATLAB tie rules), 10 contiguous time blocks CV, `recognition_error.m` (TOE), TCE/kappa, 100-resample evaluation |
| `src/feature_selection/sfs.py` | regularized greedy selection: per-step resampling of 1000 "others" + mode (MATLAB) or Fig. 2 sequence mode |

See `docs/sokolov_knn_port.md` for the list of differences between the earlier Python code and the MATLAB code, and for the validation against the paper.
