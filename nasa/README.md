# 3 ML projects on real NASA data 🪐

## 1. Exoplanet finder — `exoplanets.py`
**Data:** Kaggle → "Exoplanet Hunting in Deep Space" (Kepler light curves; `exoTrain.csv`, `exoTest.csv`; `LABEL` 2 = has a planet).
Alternative straight from NASA: the `lightkurve` library (`lightkurve.search_lightcurve("Kepler-10")`).
**Idea:** a planet passing its star dims it slightly → a 1D CNN learns to spot those dips. Classes are very imbalanced: report recall/precision, not accuracy.
**Take it further:** pull a real star with lightkurve and run your model on it; plot the dip it found.

## 2. Asteroid tracker — `asteroids.py`
**Data:** NASA NeoWs API (`api.nasa.gov`, `DEMO_KEY` works for testing; a free personal key takes a minute).
**Idea:** collect near-Earth asteroids for several months → features (size, speed, miss distance, magnitude) → classify "potentially hazardous".
**Take it further:** a Streamlit page that shows this week's closest approaches with your model's risk score.

## 3. Wildfire map — `wildfires.py`
**Data:** NASA FIRMS active fires (free `MAP_KEY` at firms.modaps.eosdis.nasa.gov/api).
**Idea:** map today's satellite fire detections; then aggregate per region per day and predict next week's activity with weather data (Open-Meteo is free).
