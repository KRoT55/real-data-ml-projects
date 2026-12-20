"""Streamlit risk dashboard. Run: streamlit run dashboard.py"""
import numpy as np
import plotly.express as px
import streamlit as st
from data import prices

st.title("📉 Crypto portfolio risk")
coins = st.multiselect("Coins", ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD"], ["BTC-USD", "ETH-USD", "SOL-USD"])
if not coins:
    st.stop()
p = prices(tuple(coins), interval="1d", period="2y")
w = np.array([st.sidebar.slider(c, 0.0, 1.0, 1 / len(coins)) for c in coins])
w = w / w.sum()
r = p.pct_change().dropna()
port = (r * w).sum(axis=1)
equity = (1 + port).cumprod()
dd = equity / equity.cummax() - 1

c1, c2, c3 = st.columns(3)
c1.metric("Total return", f"{100 * (equity.iloc[-1] - 1):.1f}%")
c2.metric("Max drawdown", f"{100 * dd.min():.1f}%")
c3.metric("1-day VaR 95%", f"{-100 * np.percentile(port, 5):.1f}%")
st.plotly_chart(px.line(equity, title="Portfolio value"), use_container_width=True)
st.plotly_chart(px.area(dd, title="Drawdown"), use_container_width=True)
st.plotly_chart(px.imshow(r.corr(), text_auto=".2f", title="Correlation"), use_container_width=True)
st.caption("Educational project, not financial advice.")
