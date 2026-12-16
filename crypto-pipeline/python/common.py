"""Small helpers shared by the scripts."""
import os
import time
from pathlib import Path

import pandas as pd
import psycopg
import requests

DATA = Path(os.environ.get("DATA_DIR", "/data"))
SYMBOLS = ["BTCUSDT", "ETHUSDT"]
COLUMNS = ["symbol", "open_time", "open", "high", "low", "close", "volume", "trades"]


def connect():
    return psycopg.connect(
        host=os.environ.get("DB_HOST", "db"), port=os.environ.get("DB_PORT", "5432"),
        dbname="crypto", user="crypto", password=os.environ["DB_PASSWORD"], autocommit=True,
    )


def query(conn, sql, params=()):
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])


def history() -> dict:
    files = {s: DATA / "history" / f"{s}.parquet" for s in SYMBOLS}
    missing = [str(f) for f in files.values() if not f.exists()]
    if missing:
        raise SystemExit(f"Missing {missing}. Run download_history.py first.")
    return {s: pd.read_parquet(f) for s, f in files.items()}


def backfill(conn, symbol, limit=500):
    """Refills recent holes from Binance. Does nothing when offline."""
    try:
        response = requests.get(
            "https://data-api.binance.vision/api/v3/klines",
            params={"symbol": symbol, "interval": "1m", "limit": limit}, timeout=10,
        )
        response.raise_for_status()
    except requests.RequestException as error:
        print(f"backfill skipped for {symbol}: {error}")
        return 0
    now = int(time.time() * 1000)
    have = set(query(conn, "SELECT open_time FROM candles WHERE symbol=%s ORDER BY open_time DESC LIMIT %s",
                     (symbol, limit + 10))["open_time"])
    rows = [
        (symbol, k[0], float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]), int(k[8]))
        for k in response.json() if k[6] < now and k[0] not in have  # closed candles we do not have
    ]
    with conn.cursor() as cur:
        cur.executemany(f"INSERT INTO candles_raw ({','.join(COLUMNS)}) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)", rows)
    return len(rows)
