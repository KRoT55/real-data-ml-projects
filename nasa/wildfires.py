"""Wildfire map: today's NASA FIRMS fire detections on an interactive map.
Get a free MAP_KEY: https://firms.modaps.eosdis.nasa.gov/api/  then: FIRMS_KEY=... python wildfires.py
"""
import io
import os
import folium
import pandas as pd
import requests
from folium.plugins import HeatMap

KEY = os.environ["FIRMS_KEY"]
AREA = os.getenv("AREA", "world")  # or a bbox "west,south,east,north", e.g. "22,44,40,53"
url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{KEY}/VIIRS_SNPP_NRT/{AREA}/1"
df = pd.read_csv(io.StringIO(requests.get(url, timeout=60).text))
print(len(df), "detections;", df.columns.tolist())

m = folium.Map(location=[df.latitude.mean(), df.longitude.mean()], zoom_start=3)
HeatMap(df[["latitude", "longitude", "frp"]].values.tolist(), radius=6).add_to(m)
m.save("fires.html")
print("open fires.html")
# Next step: run this daily, save CSVs, aggregate fires per region per day,
# join weather (open-meteo.com) and predict next-week activity.
