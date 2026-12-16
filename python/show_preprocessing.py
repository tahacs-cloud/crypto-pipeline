"""Prints a before and after example for each pre-processing operation."""
import pandas as pd
from sklearn.preprocessing import StandardScaler

from common import history
from features import FEATURES, Clipper, add_features, add_labels
from train import split_by_time

SHOWN = ["ret_1", "rsi_14", "volume_ratio"]


def title(text):
    print(f"\n===== {text} =====")


def main():
    pd.set_option("display.width", 140)
    raw = history()["BTCUSDT"]

    title("1. Indicators: BEFORE (raw candles)")
    print(raw.tail(3).to_string(index=False))
    title("1. Indicators: AFTER (same minutes)")
    print(add_features(raw).tail(3)[["open_time", "close"] + SHOWN].to_string(index=False))

    title("2. Hole in the data: one minute removed on purpose")
    sample = raw.tail(200)
    holed = add_features(sample.drop(sample.index[100]))
    print(holed.iloc[98:103][["open_time", "ret_1", "rsi_14"]].to_string(index=False))
    print("Rows right after the hole have no indicators (NaN), so they are never used.")

    data = add_labels(add_features(raw)).dropna(subset=FEATURES + ["label"])
    train, _, _ = split_by_time(data)
    clipper = Clipper().fit(train[FEATURES].values)
    clipped = pd.DataFrame(clipper.transform(train[FEATURES].values), columns=FEATURES, index=train.index)

    title("3. Outliers: the biggest one-minute jump in the training period")
    worst = train["ret_1"].abs().idxmax()
    print(f"BEFORE: {train.loc[worst, 'ret_1']:+.5f}    AFTER: {clipped.loc[worst, 'ret_1']:+.5f}")
    position = FEATURES.index("ret_1")
    print(f"Limits learned from training data: {clipper.low_[position]:+.5f} to {clipper.high_[position]:+.5f}")

    title("4. Scaling: BEFORE")
    print(clipped[SHOWN].agg(["mean", "std"]).round(5).to_string())
    title("4. Scaling: AFTER (mean 0, standard deviation 1)")
    scaled = pd.DataFrame(StandardScaler().fit_transform(clipped), columns=FEATURES)
    print(scaled[SHOWN].agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
