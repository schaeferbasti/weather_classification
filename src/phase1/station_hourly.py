"""Station data at full hours with the Phase-1 labels and blocks: the benchmark for CERRA.

``STATION_SETS`` is the station version of ``RAPID_SETS``: the rapid predictors that a ground station measures,
with the same column names and units. Not measurable there: dT_LS, C_L, LTS925, G10 and the 100 m / 925 hPa winds.
The station pressure stands in for MSLP, which makes no difference for the 3-h change.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.common.cerra.config import DEFAULT_LABEL_FILE
from src.common.cerra.labels import hourly_labels, load_expert_labels
from src.phase1.predictors import RAPID_SETS, change, solar_proxy
from src.common.sokolov_meteo import load_meteo_dataset
from src.common.eval_utils import assign_time_blocks, time_block_edges

DEFAULT_STATION_DIR = Path.home() / "Downloads" / "Physics" / "Data" / "EventsFromLocalMeteo_2020"
STATION_COLUMNS = ["V10", "RH2m", "Un10", "dUn10_3h", "dT2m_3h", "dp_3h", "S_sun"]
STATION_SETS = {event: [c for c in cols if c in STATION_COLUMNS] for event, cols in RAPID_SETS.items()}


def load_station_hourly(data_dir: Path = DEFAULT_STATION_DIR, label_file: Path = DEFAULT_LABEL_FILE) -> pd.DataFrame:
    """One row per labelled hour (the same hours as the CERRA dataset): valid_time, block, predictors, labels."""
    raw, _ = load_meteo_dataset(data_dir, drop_nan_rows=False)  # keep every hour, the models impute
    edges = time_block_edges(raw.dropna().index)  # the Phase-0 blocks are defined on the rows without NaN
    labels = hourly_labels(load_expert_labels(label_file), raw.index[raw.index.minute == 0])

    obs = raw.loc[labels.index]
    df = pd.DataFrame(index=labels.index)
    df["V10"] = obs["HorWind"]
    df["RH2m"] = obs["Hum"]
    df["Un10"] = -obs["VWind"]  # positive = onshore, as for CERRA
    df["dUn10_3h"] = change(df["Un10"], 3)
    df["dT2m_3h"] = change(obs["T"], 3)
    df["dp_3h"] = change(obs["Pres"] * 100.0, 3)  # hPa -> Pa
    df["S_sun"] = solar_proxy(df.index)
    df = df.join(labels)
    df.insert(0, "block", assign_time_blocks(df.index, edges))
    return df.rename_axis("valid_time").reset_index()
