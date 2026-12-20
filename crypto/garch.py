"""GARCH(1,1) volatility forecast vs naive baseline, rolling out-of-sample on daily BTC."""
import numpy as np
from arch import arch_model
from data import prices

r = 100 * np.log(prices(interval="1d", period="max")["BTC-USD"]).diff().dropna()
test_start = len(r) - 365
garch_f, naive_f, realised = [], [], []
for t in range(test_start, len(r)):
    train = r.iloc[t - 1000:t]
    res = arch_model(train, vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    garch_f.append(res.forecast(horizon=1).variance.values[-1, 0])
    naive_f.append(train.iloc[-20:].var())          # last 20 days realised variance
    realised.append(r.iloc[t] ** 2)

g, n, y = map(np.array, (garch_f, naive_f, realised))
qlike = lambda f: np.mean(y / f - np.log(y / f + 1e-12) - 1)   # standard loss for variance forecasts
print(f"MSE   GARCH {np.mean((g - y) ** 2):.2f}  naive {np.mean((n - y) ** 2):.2f}")
print(f"QLIKE GARCH {qlike(g):.3f}  naive {qlike(n):.3f}   (lower is better)")
