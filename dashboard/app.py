"""
Database Health Monitor — dark dashboard.
Run:  streamlit run dashboard/app.py
"""
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = ["query_latency_p95_ms", "active_connections",
           "cache_hit_ratio", "replication_lag_sec"]

st.set_page_config(page_title="DB Health Monitor", layout="wide", page_icon="🩺")
st.markdown("<style>.stApp{background:#0E1117;} h1,h2,h3{color:#E2E8F0;}</style>",
            unsafe_allow_html=True)


@st.cache_data
def load():
    return pd.read_csv(f"{ROOT}/artifacts/scored.csv", parse_dates=["ts"])


df = load()
st.title("🩺 Database Health Monitor")
st.caption("Rolling robust z-score + Isolation Forest · 14 days @ 5-min cadence")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Samples", f"{len(df):,}")
c2.metric("Alerts (z-score)", int(df.flag_zscore.sum()))
c3.metric("Incidents caught", f"{df[df.is_incident==1].flag_zscore.mean():.0%}")
c4.metric("Current p95 latency", f"{df.query_latency_p95_ms.iloc[-1]:.0f} ms")

for m in METRICS:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.ts, y=df[m], line=dict(color="#64748B", width=1), name=m))
    fl = df[df.flag_zscore]
    fig.add_trace(go.Scatter(x=fl.ts, y=fl[m], mode="markers",
                             marker=dict(color="#EF4444", size=5), name="anomaly"))
    fig.update_layout(template="plotly_dark", height=230, margin=dict(t=30, b=10),
                      title=m, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Active alerts")
alerts = df[df.flag_any][["ts"] + METRICS].tail(20)
st.dataframe(alerts, use_container_width=True)
