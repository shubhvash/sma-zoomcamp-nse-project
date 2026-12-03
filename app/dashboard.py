"""Streamlit dashboard (monitoring): signals, model quality, backtests, trades.

Run (with the API up):  uv run streamlit run app/dashboard.py
The API address can be changed with the API_URL environment variable.
"""
from __future__ import annotations

import os

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="NIFTY 100 ML trading", layout="wide")


@st.cache_data(ttl=300)
def get(path: str, **params) -> pd.DataFrame | dict:
    r = requests.get(f"{API}{path}", params=params, timeout=60)
    r.raise_for_status()
    data = r.json()
    return pd.DataFrame(data) if isinstance(data, list) else data


try:
    health = get("/health")
except requests.RequestException as exc:
    st.error(f"API not reachable at {API}: {exc}")
    st.stop()

info = health.get("run_info") or {}
st.title("NIFTY 100 weekly ML trading")
st.caption(f"Last data date: **{info.get('last_data_date', '?')}**, pipeline run at {info.get('run_at', '?')}. "
           "Signals are decided after the NSE close and executed at the next open; holding period 5 trading days.")

with st.sidebar:
    st.header("Controls")
    if st.button("Refresh data + predictions"):
        r = requests.post(f"{API}/refresh", timeout=10)
        st.write(r.json())
    st.write("Refresh status:", health.get("refresh"))
    if st.button("Clear cache"):
        st.cache_data.clear()

tab_sig, tab_bt, tab_models, tab_trades, tab_stock = st.tabs(
    ["Latest signals", "Backtest", "Models", "Trades", "Stock explorer"])

with tab_sig:
    sig = get("/signals/latest")
    st.subheader("Top-10 for the next trading day")
    st.dataframe(sig, width="stretch", hide_index=True)
    st.info("Ranked by the model of the strategy chosen on the 2023-24 validation period; BUY = probability above its validation threshold.")

with tab_bt:
    eq = get("/equity")
    eq["Date"] = pd.to_datetime(eq["Date"])
    long = eq.melt(id_vars="Date", var_name="strategy", value_name="equity")
    st.plotly_chart(px.line(long, x="Date", y="equity", color="strategy",
                            title="Test-period (out-of-sample) equity curves, INR 10 lakh start"), width="stretch")
    sm = get("/metrics/strategies")
    st.markdown("Strategy choice is made on the **valid** period (2023-24); the **test** period (2025 onward) is out-of-sample.")
    period = st.radio("Period", ["test", "valid"], horizontal=True)
    st.dataframe(sm[sm.period == period], width="stretch", hide_index=True)
    st.subheader("Vector simulations")
    st.dataframe(get("/metrics/vector"), width="stretch", hide_index=True)

with tab_models:
    st.dataframe(get("/metrics/models"), width="stretch", hide_index=True)

with tab_trades:
    sm = get("/metrics/strategies")
    best = sm.loc[sm.get("chosen_on_valid", False) == True, "strategy"]
    options = [s for s in sm.strategy.unique() if s != "NIFTY50 buy&hold"]
    strat = st.selectbox("Strategy (test-period trades)", options,
                         index=options.index(best.iloc[0]) if len(best) else 0)
    tr = get("/trades", strategy=strat, last=500)
    if len(tr):
        st.plotly_chart(px.histogram(tr, x="return_%", nbins=50, title="Trade returns (%)"), width="stretch")
        st.dataframe(tr.sort_values("exit_date", ascending=False), width="stretch", hide_index=True)

with tab_stock:
    sym = st.text_input("NSE symbol", "RELIANCE")
    p = get("/predictions", symbol=sym, days=250)
    if len(p):
        p["Date"] = pd.to_datetime(p["Date"])
        st.plotly_chart(px.line(p, x="Date", y=["pred_ens", "pred_rf", "pred_mlp"], title=f"{sym}: P(5-day return > 0)"),
                        width="stretch")
        st.plotly_chart(px.line(p, x="Date", y="Close", title=f"{sym}: close"), width="stretch")
