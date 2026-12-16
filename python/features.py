"""The ONE place where features and labels are defined.
Training and live prediction both import this file, so they cannot disagree."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

MINUTE = 60_000
HORIZON = 15          # minutes ahead we predict
THRESHOLD = 0.0015    # a move under 0.15% counts as "flat"
MIN_CONFIDENCE = 0.45  # below this the live signal is "wait"
LABELS = ["down", "flat", "up"]

FEATURES = [
    "ret_1", "ret_5", "ret_15", "ret_60", "volatility_15", "volatility_60",
    "volume_ratio", "trades_ratio", "rsi_14", "dist_ma_15", "dist_ma_60", "range",
]


def add_features(candles: pd.DataFrame) -> pd.DataFrame:
    """candles: one symbol, columns open_time, high, low, close, volume, trades."""
    df = candles.sort_values("open_time").drop_duplicates("open_time").reset_index(drop=True)
    close = df["close"]
    for n in (1, 5, 15, 60):
        df[f"ret_{n}"] = close.pct_change(n)
    for n in (15, 60):
        df[f"volatility_{n}"] = df["ret_1"].rolling(n).std()
        df[f"dist_ma_{n}"] = close / close.rolling(n).mean() - 1
    df["volume_ratio"] = df["volume"] / df["volume"].rolling(60).mean()
    df["trades_ratio"] = df["trades"] / df["trades"].rolling(60).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi_14"] = np.where(gain + loss == 0, 50.0, 100 * gain / (gain + loss))
    df["range"] = (df["high"] - df["low"]) / close
    # A row is usable only if the 60 minutes before it have no hole.
    complete = df["open_time"] - df["open_time"].shift(60) == 60 * MINUTE
    df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan).where(complete)
    return df


def move_label(change: float) -> str:
    if change > THRESHOLD:
        return "up"
    if change < -THRESHOLD:
        return "down"
    return "flat"


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Looks into the future, so it is used for training only."""
    change = df["close"].shift(-HORIZON) / df["close"] - 1
    known = df["open_time"].shift(-HORIZON) - df["open_time"] == HORIZON * MINUTE
    df["label"] = change.where(known).map(move_label, na_action="ignore")
    return df


class Clipper(BaseEstimator, TransformerMixin):
    """Outlier treatment: limits each feature to its 1st-99th percentile.
    The limits are learned from the training period only."""

    def fit(self, X, y=None):
        self.low_, self.high_ = np.nanpercentile(X, [1, 99], axis=0)
        return self

    def transform(self, X):
        return np.clip(X, self.low_, self.high_)
