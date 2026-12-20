# 3 projects on real F1 data 🏎️

**Data:** the `fastf1` Python library — lap timing, tyres and car telemetry for every session since 2018. Free, no key. First load of a race takes a minute; it is cached after.

## 1. Tyre degradation model — `degradation.py`
Predict lap time from tyre compound, tyre age and lap number (fuel burn). Output: seconds lost per lap for each compound.
**Take it further:** train on several races, add track temperature (`session.weather_data`).

## 2. Pit-stop strategy simulator — `strategy.py`
Uses the degradation rates to compare 1-stop vs 2-stop strategies with Monte Carlo (random lap noise and a safety-car chance).
**Take it further:** pick the optimal pit lap and compare with what teams actually did.

## 3. Telemetry battle app — `telemetry_app.py`
Streamlit app: pick a race and two drivers → speed, throttle and brake along the fastest lap.
Run: `streamlit run telemetry_app.py`. Deploy free on Streamlit Community Cloud.
