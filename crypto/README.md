# 3 quant projects on free crypto data 📈

**Data:** `yfinance` (`BTC-USD`, `ETH-USD`, … hourly data for the last ~2 years, daily for much longer). No key.
`data.py` downloads and caches it to CSV.

## 1. Volatility forecaster — `garch.py`
GARCH(1,1) with the `arch` library vs a naive baseline (yesterday's realised volatility), evaluated out of sample.
**Take it further:** compare GARCH, EGARCH and a gradient boosting model on the same test window.

## 2. Honest backtester — `backtest.py`
A momentum signal tested with walk-forward splits, trading fees and slippage. Shows hit rate vs. actual profit — usually the punchline is "accurate but unprofitable".
**Take it further:** add your own ML signal and see if it survives the costs.

## 3. Portfolio risk dashboard — `dashboard.py`
Streamlit: drawdowns, correlations and historical Value at Risk for a few coins. Run: `streamlit run dashboard.py`.

_Educational projects, not financial advice._
