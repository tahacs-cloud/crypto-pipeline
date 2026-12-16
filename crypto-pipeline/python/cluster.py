"""Optional second technique: groups market periods with K-means."""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from common import DATA, history
from features import add_features

COLUMNS = ["volatility_60", "ret_60", "volume_ratio"]

data = pd.concat(add_features(df) for df in history().values()).dropna(subset=COLUMNS)
scaled = StandardScaler().fit_transform(data[COLUMNS].clip(data[COLUMNS].quantile(0.01), data[COLUMNS].quantile(0.99), axis=1))
data["group"] = KMeans(n_clusters=3, n_init=10, random_state=1).fit_predict(scaled)
summary = data.groupby("group")[COLUMNS].mean()
summary["share"] = data["group"].value_counts(normalize=True)
summary.round(5).to_csv(DATA / "clusters.csv")
print(summary.round(5))
