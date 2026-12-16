"""Offline demo: sends recorded candles to Kafka as if they were live.
They appear as REPLAY-BTCUSDT and never mix with real data."""
import json
import time

from kafka import KafkaProducer

from common import COLUMNS, connect, history

WARMUP, LIVE = 200, 600

# Start clean, so the demo can be run again and again.
with connect() as conn:
    conn.execute("DELETE FROM candles_raw WHERE symbol LIKE 'REPLAY-%'")
    conn.execute("DELETE FROM signals WHERE symbol LIKE 'REPLAY-%'")

producer = KafkaProducer(bootstrap_servers="kafka:9092", value_serializer=lambda v: json.dumps(v).encode())
df = history()["BTCUSDT"].tail(WARMUP + LIVE).assign(symbol="REPLAY-BTCUSDT")
rows = json.loads(df[COLUMNS].to_json(orient="records"))
for row in rows[:WARMUP]:
    producer.send("candles", row)
producer.flush()
print("warm-up sent, now one candle every 3 seconds. Ctrl+C to stop.")
for row in rows[WARMUP:]:
    producer.send("candles", row)
    producer.flush()
    time.sleep(3)
