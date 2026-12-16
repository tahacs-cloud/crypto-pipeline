"""Every few seconds: read new candles, predict, and score old predictions."""
import time

import joblib
import numpy as np

from common import DATA, SYMBOLS, backfill, connect, query
from features import FEATURES, HORIZON, MIN_CONFIDENCE, MINUTE, add_features, move_label


def explain(row, bundle):
    """The three features that are both unusual now and useful to the model."""
    unusual = (row[FEATURES].astype(float) - bundle["mean"]) / bundle["std"]
    top = (unusual.abs() * bundle["importance"]).sort_values(ascending=False).head(3).index
    return ", ".join(f"{name} {'high' if unusual[name] > 0 else 'low'}" for name in top)


def predict(conn, symbol, bundle):
    candles = query(conn, "SELECT * FROM candles WHERE symbol=%s ORDER BY open_time DESC LIMIT 200", (symbol,))
    if candles.empty:
        return None
    latest = add_features(candles).iloc[-1]
    if latest[FEATURES].isna().any():
        return None  # not enough continuous history yet
    probabilities = bundle["model"].predict_proba(latest[FEATURES].values.astype(float).reshape(1, -1))[0]
    best = int(np.argmax(probabilities))
    signal, confidence = bundle["model"].classes_[best], float(probabilities[best])
    if signal == "flat" or confidence < MIN_CONFIDENCE:
        signal = "wait"
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO signals (symbol, open_time, price, signal, confidence, reasons) "
            "VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
            (symbol, int(latest["open_time"]), float(latest["close"]), str(signal), confidence, explain(latest, bundle)),
        )
    return signal


def score(conn):
    waiting = query(conn, """
        SELECT s.symbol, s.open_time, s.price, c.close AS later
        FROM signals s JOIN candles c
          ON c.symbol = s.symbol AND c.open_time = s.open_time + %s
        WHERE s.actual IS NULL""", (HORIZON * MINUTE,))
    with conn.cursor() as cur:
        for row in waiting.itertuples():
            cur.execute("UPDATE signals SET actual=%s WHERE symbol=%s AND open_time=%s",
                        (move_label(row.later / row.price - 1), row.symbol, int(row.open_time)))


def has_hole(conn, symbol):
    times = query(conn, "SELECT open_time FROM candles WHERE symbol=%s ORDER BY open_time DESC LIMIT 61", (symbol,))
    if len(times) < 61:
        return True
    stale = time.time() * 1000 - times.open_time.iloc[0] > 3 * MINUTE
    return stale or times.open_time.iloc[0] - times.open_time.iloc[-1] != 60 * MINUTE


def step(conn, bundle, last_backfill):
    for symbol in query(conn, "SELECT DISTINCT symbol FROM candles")["symbol"].tolist() or SYMBOLS:
        # Refill real symbols (never replay ones), at most once a minute.
        if symbol in SYMBOLS and time.time() - last_backfill.get(symbol, 0) > 60 and has_hole(conn, symbol):
            added = backfill(conn, symbol)
            last_backfill[symbol] = time.time()
            if added:
                print(f"refilled {added} candles for {symbol}")
        predict(conn, symbol, bundle)
    score(conn)


def main():
    model_file = DATA / "model.joblib"
    while not model_file.exists():
        print("waiting for a model: run train.py")
        time.sleep(15)
    bundle, loaded, last_backfill, conn = None, 0, {}, None
    while True:
        try:
            if model_file.stat().st_mtime != loaded:  # picks up a retrained model by itself
                bundle, loaded = joblib.load(model_file), model_file.stat().st_mtime
                print("model loaded:", bundle["name"])
            conn = conn if conn and not conn.closed else connect()
            step(conn, bundle, last_backfill)
        except Exception as error:  # keep running whatever happens
            print("error, retrying:", error)
            conn = None
        time.sleep(2)


if __name__ == "__main__":
    main()
