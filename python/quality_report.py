"""Writes the data quality report you show the jury."""
from common import DATA, history
from features import HORIZON, MINUTE, THRESHOLD, add_features, add_labels


def report(symbol, df):
    times = df["open_time"].sort_values()
    expected = (times.iloc[-1] - times.iloc[0]) // MINUTE + 1
    returns = df.sort_values("open_time")["close"].pct_change()
    outliers = int(((returns - returns.mean()).abs() > 6 * returns.std()).sum())
    labelled = add_labels(add_features(df))
    balance = labelled["label"].value_counts(normalize=True).round(3).to_dict()
    return "\n".join([
        f"== {symbol}",
        f"rows: {len(df):,}",
        f"missing values: {int(df.isna().sum().sum())}",
        f"duplicate minutes: {int(times.duplicated().sum())}",
        f"missing minutes: {int(expected - times.nunique()):,}",
        f"impossible candles (high < low or price <= 0): {int(((df.high < df.low) | (df.close <= 0)).sum())}",
        f"minutes with no trade: {int((df.volume == 0).sum()):,}",
        f"extreme price jumps (more than 6 standard deviations): {outliers:,}",
        f"class balance over {HORIZON} minutes (threshold {THRESHOLD:.2%}): {balance}",
    ])


if __name__ == "__main__":
    text = "\n\n".join(report(s, df) for s, df in history().items())
    (DATA / "quality_report.txt").write_text(text + "\n")
    print(text)
