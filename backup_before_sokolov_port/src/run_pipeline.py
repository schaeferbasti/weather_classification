import pandas as pd

from src.feature_selection.fs_utils import select_features

# Import Data
data_1 = pd.read_parquet("../data/matrice_cluster_1.parquet")
data_2 = pd.read_parquet("../data/matrice_cluster_2.parquet")
data_3 = pd.read_parquet("../data/matrice_cluster_3.parquet")
data_4 = pd.read_parquet("../data/matrice_cluster_4.parquet")
data_5 = pd.read_parquet("../data/matrice_cluster_5.parquet")
data_6 = pd.read_parquet("../data/matrice_cluster_6.parquet")
data_7 = pd.read_parquet("../data/matrice_cluster_7.parquet")
data_8 = pd.read_parquet("../data/matrice_cluster_8.parquet")
data_9 = pd.read_parquet("../data/matrice_cluster_9.parquet")
data_10 = pd.read_parquet("../data/matrice_cluster_10.parquet")
datasets = [data_1, data_2, data_3, data_4, data_5, data_6, data_7, data_8, data_9, data_10]
selected_features_list = []

# Feature Selection
i = 0
for data in datasets:
    i += 1
    X, y = data.drop(columns="Event"), data["Event"]
    selected_features = select_features("sfs", X, y, time_limit=None, max_features=10, random_state=i)
    selected_features_list.append(selected_features)

with open("../data/selected_features_list.txt", "w") as f:
    f.write(selected_features_list.__str__())

# Analysis
values = pd.DataFrame(
    item
    for selected_features in selected_features_list
    for item in selected_features
)

# Aggregate values per feature
ranking = (
    values
    .groupby("feature", as_index=False)["value"]
    .agg(
        mean_value="mean",
        std_value="std",
        n="count",
    )
    .sort_values(
        "mean_value",
        key=lambda x: x.abs(),
        ascending=False,
    )
    .reset_index(drop=True)
)

ranking.index += 1
ranking.index.name = "rank"

print(ranking.to_string(
        formatters={
            "mean_value": lambda x: f"{x:.6f}",
            "std_value": lambda x: f"{x:.6f}",
        }
    )
)

with open("../data/selected_features_list.txt", "w") as f:
    f.write(ranking.to_string(
        formatters={
            "mean_value": lambda x: f"{x:.6f}",
            "std_value": lambda x: f"{x:.6f}",
        }
    ))
