-- Runs once, when the database is first created.
CREATE TABLE candles_raw (
  symbol      text             NOT NULL,
  open_time   bigint           NOT NULL,  -- UTC milliseconds
  open        double precision NOT NULL,
  high        double precision NOT NULL,
  low         double precision NOT NULL,
  close       double precision NOT NULL,
  volume      double precision NOT NULL,
  trades      bigint           NOT NULL,
  received_at timestamptz      NOT NULL DEFAULT now()
);
CREATE INDEX ON candles_raw (symbol, open_time DESC);

-- Duplicates can arrive (restarts, gap refills). Everyone reads this clean view.
CREATE VIEW candles AS
SELECT DISTINCT ON (symbol, open_time) *
FROM candles_raw
ORDER BY symbol, open_time, received_at DESC;

CREATE TABLE signals (
  symbol     text             NOT NULL,
  open_time  bigint           NOT NULL,
  price      double precision NOT NULL,
  signal     text             NOT NULL,  -- up, down or wait
  confidence double precision NOT NULL,
  reasons    text             NOT NULL,
  actual     text,                       -- filled 15 minutes later: up, down or flat
  created_at timestamptz      NOT NULL DEFAULT now(),
  PRIMARY KEY (symbol, open_time)
);
