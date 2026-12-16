# Crypto decision support

Follow the "Windows step by step" guide. Short version:

    copy .env.example .env
    docker compose build
    docker compose up -d
    docker compose run --rm lab python download_history.py
    docker compose run --rm lab python train.py

NiFi: https://localhost:8443/nifi   Dashboard: http://localhost:8501
A study project. It never places trades.
