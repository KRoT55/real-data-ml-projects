"""Pit-stop strategy Monte Carlo using degradation.csv from degradation.py."""
import numpy as np
import pandas as pd

LAPS, PIT_LOSS, BASE = 57, 22.0, 95.0          # race laps, seconds lost in the pit lane, base lap time
OFFSET = {"SOFT": 0.0, "MEDIUM": 0.4, "HARD": 0.8}  # fresh-tyre pace gap, adjust per track
deg = pd.read_csv("degradation.csv").set_index("compound")["deg_s_per_lap"].to_dict()
rng = np.random.default_rng(0)


def race_time(stints):
    """stints: [(compound, n_laps), ...]"""
    t, lap = 0.0, 0
    for i, (c, n) in enumerate(stints):
        age = np.arange(n)
        t += np.sum(BASE + OFFSET[c] + deg.get(c, 0.08) * age + rng.normal(0, 0.3, n))
        lap += n
        if i < len(stints) - 1:
            sc = rng.random() < 0.15           # safety car makes the stop cheaper
            t += PIT_LOSS * (0.5 if sc else 1.0)
    assert lap == LAPS
    return t


strategies = {
    "1-stop M-H": [("MEDIUM", 22), ("HARD", 35)],
    "1-stop S-H": [("SOFT", 15), ("HARD", 42)],
    "2-stop S-M-S": [("SOFT", 15), ("MEDIUM", 25), ("SOFT", 17)],
}
for name, s in strategies.items():
    times = np.array([race_time(s) for _ in range(2000)])
    print(f"{name:14s} mean {times.mean():8.1f}s  p10 {np.percentile(times,10):8.1f}  p90 {np.percentile(times,90):8.1f}")
