"""Asteroid tracker: NASA NeoWs -> dataset -> 'potentially hazardous' classifier."""
import datetime as dt
import os
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

KEY = os.getenv("NASA_API_KEY", "DEMO_KEY")


def fetch(weeks=12):
    rows, start = [], dt.date.today() - dt.timedelta(weeks=weeks)
    for w in range(weeks):  # the feed endpoint allows max 7 days per request
        s = start + dt.timedelta(weeks=w)
        r = requests.get("https://api.nasa.gov/neo/rest/v1/feed",
                         params={"start_date": s, "end_date": s + dt.timedelta(days=6), "api_key": KEY}, timeout=30)
        r.raise_for_status()
        for day in r.json()["near_earth_objects"].values():
            for a in day:
                ap = a["close_approach_data"][0]
                rows.append({
                    "name": a["name"],
                    "magnitude": a["absolute_magnitude_h"],
                    "diameter_km": a["estimated_diameter"]["kilometers"]["estimated_diameter_max"],
                    "speed_kms": float(ap["relative_velocity"]["kilometers_per_second"]),
                    "miss_km": float(ap["miss_distance"]["kilometers"]),
                    "hazardous": a["is_potentially_hazardous_asteroid"],
                })
    return pd.DataFrame(rows).drop_duplicates("name")


if __name__ == "__main__":
    df = fetch()
    df.to_csv("asteroids.csv", index=False)
    print(df.sort_values("miss_km").head(10))
    X, y = df[["magnitude", "diameter_km", "speed_kms", "miss_km"]], df["hazardous"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, stratify=y, test_size=0.25, random_state=0)
    clf = RandomForestClassifier(300, class_weight="balanced", random_state=0).fit(Xtr, ytr)
    print(classification_report(yte, clf.predict(Xte)))
    print(dict(zip(X.columns, clf.feature_importances_.round(3))))
