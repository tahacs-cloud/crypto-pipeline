"""Downloads monthly 1-minute candles from Binance public data.
Usage: python download_history.py [number_of_months]"""
import io
import sys
import zipfile
from datetime import date

import pandas as pd
import requests

from common import DATA, SYMBOLS

RAW = ["open_time", "open", "high", "low", "close", "volume", "close_time",
       "quote_volume", "trades", "taker_base", "taker_quote", "ignore"]
KEEP = ["open_time", "open", "high", "low", "close", "volume", "trades"]


def last_months(n):
    year, month = date.today().year, date.today().month
    months = []
    for _ in range(n):
        month -= 1
        if month == 0:
            year, month = year - 1, 12
        months.append(f"{year}-{month:02d}")
    return months[::-1]


def parse(csv_bytes):
    df = pd.read_csv(io.BytesIO(csv_bytes), header=None, names=RAW)
    df = df.apply(pd.to_numeric, errors="coerce").dropna(subset=["open_time"])  # drops a header row if present
    df = df[KEEP]
    micro = df["open_time"] > 10**14  # recent spot files use microseconds
    df.loc[micro, "open_time"] = df.loc[micro, "open_time"] // 1000
    return df.astype({"open_time": "int64", "trades": "int64"})


def main(months=6):
    out = DATA / "history"
    out.mkdir(parents=True, exist_ok=True)
    for symbol in SYMBOLS:
        parts = []
        for month in last_months(months):
            url = f"https://data.binance.vision/data/spot/monthly/klines/{symbol}/1m/{symbol}-1m-{month}.zip"
            response = requests.get(url, timeout=120)
            if response.status_code == 404:
                print(f"{symbol} {month}: not published yet, skipped")
                continue
            response.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                parts.append(parse(archive.read(archive.namelist()[0])))
            print(f"{symbol} {month}: {len(parts[-1]):,} rows")
        if not parts:
            raise SystemExit(f"No data downloaded for {symbol}. Check your internet connection.")
        pd.concat(parts).sort_values("open_time").to_parquet(out / f"{symbol}.parquet", index=False)
    print("Done:", out)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
