"""Tyre degradation: seconds lost per lap of tyre age, per compound."""
import fastf1
import pandas as pd
from sklearn.linear_model import LinearRegression

import os
os.makedirs(".f1cache", exist_ok=True)
fastf1.Cache.enable_cache(".f1cache")
YEAR, RACE = 2024, "Bahrain"

session = fastf1.get_session(YEAR, RACE, "R")
session.load(telemetry=False, weather=False)
laps = session.laps.pick_quicklaps().pick_wo_box()  # drop slow laps, in/out laps
df = laps[["Driver", "LapNumber", "Compound", "TyreLife", "LapTime"]].dropna()
df["LapTime"] = df["LapTime"].dt.total_seconds()

rows = []
for compound, g in df.groupby("Compound"):
    if len(g) < 30:
        continue
    X = pd.get_dummies(g[["TyreLife", "LapNumber", "Driver"]], columns=["Driver"])  # driver = pace offset
    m = LinearRegression().fit(X, g["LapTime"])
    coef = dict(zip(X.columns, m.coef_))
    rows.append({"compound": compound, "deg_s_per_lap": coef["TyreLife"], "fuel_s_per_lap": coef["LapNumber"], "laps": len(g)})

res = pd.DataFrame(rows).sort_values("deg_s_per_lap")
print(res.round(3).to_string(index=False))
res.to_csv("degradation.csv", index=False)
