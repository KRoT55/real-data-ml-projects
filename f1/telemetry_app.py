"""Streamlit: compare two drivers' fastest laps. Run: streamlit run telemetry_app.py"""
import os
import fastf1
import plotly.graph_objects as go
import streamlit as st

os.makedirs(".f1cache", exist_ok=True)
fastf1.Cache.enable_cache(".f1cache")
st.title("🏎️ Telemetry battle")
year = st.selectbox("Year", [2025, 2024, 2023], index=1)
race = st.text_input("Race", "Monza")


@st.cache_resource
def load(y, r):
    s = fastf1.get_session(y, r, "Q")
    s.load(weather=False, messages=False)
    return s


s = load(year, race)
drivers = sorted(s.laps["Driver"].unique())
d1, d2 = st.columns(2)
a = d1.selectbox("Driver A", drivers, 0)
b = d2.selectbox("Driver B", drivers, 1)
for channel in ["Speed", "Throttle", "Brake"]:
    fig = go.Figure()
    for d in (a, b):
        lap = s.laps.pick_drivers(d).pick_fastest()
        tel = lap.get_car_data().add_distance()
        lt = lap["LapTime"].total_seconds()
        fig.add_trace(go.Scatter(x=tel["Distance"], y=tel[channel], name=f"{d} {int(lt // 60)}:{lt % 60:06.3f}"))
    fig.update_layout(title=channel, xaxis_title="distance (m)", height=300)
    st.plotly_chart(fig, use_container_width=True)
