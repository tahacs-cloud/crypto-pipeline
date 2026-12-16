import time

import altair as alt
import pandas as pd
import streamlit as st

from common import connect, query
from features import HORIZON

st.set_page_config(page_title="Crypto decision support", layout="wide")
st.title("Crypto decision support")
st.caption("A study project. It advises and never places trades. Not financial advice.")


@st.fragment(run_every="3s")
def live():
    try:
        conn = connect()
    except Exception as error:
        st.error(f"Database unreachable: {error}")
        return
    with conn:
        symbols = query(conn, "SELECT DISTINCT symbol FROM candles ORDER BY symbol")["symbol"].tolist()
        if not symbols:
            st.info("No data yet. Start the NiFi flow.")
            return
        symbol = st.selectbox("Market", symbols, key="market")
        candles = query(conn, "SELECT open_time, close, received_at FROM candles WHERE symbol=%s "
                              "ORDER BY open_time DESC LIMIT 240", (symbol,))
        signals = query(conn, "SELECT * FROM signals WHERE symbol=%s ORDER BY open_time DESC LIMIT 500", (symbol,))

    age = time.time() - candles["received_at"].max().timestamp()
    if age > 150:
        st.warning(f"No new data for {int(age)} seconds. Check NiFi, Kafka and Spark.")
    a, b, c, d = st.columns(4)
    a.metric("Last price", f"{candles['close'].iloc[0]:,.2f}")
    if not signals.empty:
        latest = signals.iloc[0]
        b.metric(f"Next {HORIZON} minutes", latest["signal"].upper())
        c.metric("Confidence", f"{latest['confidence']:.0%}")
        st.write("Main reasons:", latest["reasons"])
    scored = signals[signals["actual"].notna() & (signals["signal"] != "wait")]
    d.metric("Past up/down accuracy", f"{(scored.signal == scored.actual).mean():.0%}" if len(scored) else "n/a",
             help=f"{len(scored)} scored signals")
    d.caption(f"Based on {len(scored)} scored signals")

    prices = candles.assign(time=pd.to_datetime(candles.open_time, unit="ms"))
    st.altair_chart(alt.Chart(prices).mark_line().encode(
        x=alt.X("time:T", title=None),
        y=alt.Y("close:Q", title="price", scale=alt.Scale(zero=False))),  # zoom on the price range
        width="stretch")
    if not signals.empty:
        table = signals.head(20).assign(time=pd.to_datetime(signals.head(20).open_time, unit="ms"))
        st.dataframe(table[["time", "price", "signal", "confidence", "actual"]], hide_index=True)


live()
