"""Download and cache crypto prices with yfinance."""
import os
import pandas as pd
import yfinance as yf


def prices(tickers=("BTC-USD",), interval="1h", period="730d"):
    key = f"prices_{'_'.join(tickers)}_{interval}_{period}.csv"
    if os.path.exists(key):
        return pd.read_csv(key, index_col=0, parse_dates=True)
    df = yf.download(list(tickers), interval=interval, period=period, auto_adjust=True, progress=False)["Close"]
    if isinstance(df, pd.Series):
        df = df.to_frame(tickers[0])
    df = df.dropna()
    df.to_csv(key)
    return df


if __name__ == "__main__":
    print(prices().tail())
