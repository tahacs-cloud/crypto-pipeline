# Crypto decision support

Real-time Big Data pipeline that predicts short-term cryptocurrency price movements (BTC and ETH) and presents them as decision support. It advises and never places trades.

## Architecture

    Binance (live candles)
      -> Apache NiFi          ingestion, cleaning, validation
      -> Apache Kafka         message buffer
      -> Spark Streaming      typing, filtering, deduplication
      -> PostgreSQL           storage
      -> Predictor            up / down / wait signal, 15 minutes ahead
      -> Streamlit dashboard

## Requirements

Docker Desktop and an internet connection.

## Installation

Create the configuration file and set the passwords in it:

    copy .env.example .env

Build and start the services:

    docker compose build
    docker compose up -d

In NiFi, add a process group from `nifi/NiFi_Flow.json`, enable its controller services and start it.

Download the historical data and train the model:

    docker compose run --rm lab python download_history.py
    docker compose run --rm lab python train.py

## Usage

| Interface | Address |
|---|---|
| Dashboard | http://localhost:8501 |
| NiFi | https://localhost:8443/nifi |

Start and stop an installed system:

    docker compose start
    docker compose stop

`docker compose down -v` deletes the stored data and the NiFi flow.

After a stop or a network cut, the predictor refills missed candles from Binance, up to about the last 8 hours. If the dashboard keeps reporting no new data, restart the ConnectWebSocket processor in NiFi.

## Analysis

    docker compose run --rm lab python quality_report.py
    docker compose run --rm lab python show_preprocessing.py
    docker compose run --rm lab python cluster.py

## Offline replay

Sends recorded candles through the pipeline as if they were live. They appear as `REPLAY-BTCUSDT` and never mix with real data.

    docker compose run --rm lab python replay.py
