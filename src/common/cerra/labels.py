"""Expert labels: 15-min table -> hourly one-versus-others targets (Planning.md Appendix G.2).

The label file ``matrice_cluster_usa_AS_PlusFronts.xlsx`` has the same 42 431 time stamps and the
same labels as the ``.mat`` file used in Phase 0 (checked: identical after matching by time;
the +1-day shift noted in docs/sokolov_knn_port.md only affected the old parquet files).
Its rows are NOT in chronological order, so they are sorted here.

``Event`` is one exclusive class (O/B/F/S); the four columns *Sea breezes / Fogs / Storms /
Passage of Front* are independent flags, so a front can overlap with fog or a high-wind event.
The binary targets use these flags.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

TARGETS = {"breeze": ("Sea breezes", "B"), "fog": ("Fogs", "F"), "hwe": ("Storms", "S"),
           "front": ("Passage of Front", "P")}
EVENT_NAMES = {"O": "Other", "B": "Sea breeze", "F": "Fog", "S": "HWE"}
OFFSETS_MIN = [-30, -15, 0, 15, 30]  # 15-min labels in the centred one-hour window


def load_expert_labels(label_file: Path) -> pd.DataFrame:
    """15-min labels, sorted by time: ``Event`` (exclusive class) plus binary ``y_<event>`` columns."""
    raw = pd.read_excel(label_file)
    time = pd.to_datetime(raw["Dates"]).dt.normalize() + pd.to_timedelta(
        pd.to_datetime(raw["hour UTC"]).dt.strftime("%H:%M:%S")
    )
    labels = pd.DataFrame({"Event": raw["Event"].map(EVENT_NAMES).to_numpy()}, index=pd.DatetimeIndex(time, name="time"))
    for name, (column, code) in TARGETS.items():
        labels[f"y_{name}"] = raw[column].eq(code).astype(int).to_numpy()
    if labels.index.has_duplicates:
        raise ValueError("Duplicated time stamps in the label file")
    if labels["Event"].isna().any():
        raise ValueError(f"Unknown Event codes: {raw['Event'][labels['Event'].isna().to_numpy()].unique()}")
    return labels.sort_index()


def hourly_labels(labels_15min: pd.DataFrame, hours: pd.DatetimeIndex) -> pd.DataFrame:
    """Hourly targets for every event in three variants (Planning.md Appendix G.2):

    * ``y_<event>``           tolerant: 1 if any of the five 15-min labels in [t-30 min, t+30 min] is positive
                              (the primary Phase-1 target; retrospective, not usable for forecasting);
    * ``y_<event>_exact``     the 15-min label at the full hour t;
    * ``y_<event>_majority``  1 if at least 3 of the five labels in the window are positive.

    ``Event`` is the exclusive class at the full hour (for Phase-0-style four-class comparisons).
    Hours without a label at t are dropped; missing neighbours near the ends of the campaign are ignored.
    """
    hours = pd.DatetimeIndex(hours).intersection(labels_15min.index)
    y_cols = [c for c in labels_15min.columns if c.startswith("y_")]
    window = pd.concat(
        [labels_15min[y_cols].reindex(hours + pd.Timedelta(minutes=m)).set_axis(hours) for m in OFFSETS_MIN],
        keys=OFFSETS_MIN,
    )
    out = pd.DataFrame(index=hours.rename("valid_time"))
    out["Event"] = labels_15min.loc[hours, "Event"].to_numpy()
    tolerant = window.groupby(level=1).max()
    majority = window.groupby(level=1).sum() >= 3
    for col in y_cols:
        out[col] = tolerant[col].astype(int)
        out[f"{col}_exact"] = labels_15min.loc[hours, col].to_numpy()
        out[f"{col}_majority"] = majority[col].astype(int)
    return out
