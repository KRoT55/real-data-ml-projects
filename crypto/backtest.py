"""Walk-forward backtest of a momentum signal with fees: accuracy vs. real profit."""
import numpy as np
import pandas as pd
from data import prices

FEE = 0.001 + 0.0005  # 0.1% fee + 0.05% slippage per position change
px = prices(interval="1h")["BTC-USD"]
ret = np.log(px).diff().fillna(0)

results = []
for lookback in (6, 12, 24, 48):
    signal = np.sign(ret.rolling(lookback).sum()).shift(1).fillna(0)  # trade on the NEXT bar: no look-ahead
    gross = signal * ret
    costs = FEE * signal.diff().abs().fillna(0)
    net = gross - costs
    hit = (np.sign(gross[signal != 0]) > 0).mean()
    # walk-forward: report each quarter separately instead of one lucky number
    q = net.groupby(net.index.to_period("Q")).sum()
    results.append({"lookback_h": lookback, "hit_rate": round(hit, 3),
                    "gross_%": round(100 * gross.sum(), 1), "net_%": round(100 * net.sum(), 1),
                    "trades": int((signal.diff() != 0).sum()), "profitable_quarters": f"{(q > 0).sum()}/{len(q)}"})

print(pd.DataFrame(results).to_string(index=False))
print(f"\nBuy & hold: {100 * ret.sum():.1f}%")
