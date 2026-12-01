"""
Download historical Nifty50 index (^NSEI) and 10 major constituent stocks
from 2021-06-01 to 2026-01-01 so all 2022-2024 shock events have a full
120-trading-day pre-event estimation window [-125, -6].
"""

import yfinance as yf
import pandas as pd

START_DATE = "2021-06-01"
END_DATE = "2026-01-01"

CONSTITUENTS = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "BAJFINANCE.NS",
    "MARUTI.NS",
    "ICICIBANK.NS",
    "M&M.NS",
    "SUNPHARMA.NS",
    "LT.NS",
]


def main() -> None:
    index_df = yf.download("^NSEI", start=START_DATE, end=END_DATE, progress=False, auto_adjust=True)
    if isinstance(index_df.columns, pd.MultiIndex):
        index_df = index_df.xs("^NSEI", level=1, axis=1)
    index_df.to_csv("Nifty50.csv")
    print(f"Saved Nifty50.csv ({len(index_df)} rows)")

    stock_raw = yf.download(CONSTITUENTS, start=START_DATE, end=END_DATE, progress=False, auto_adjust=True)
    stock_close = stock_raw["Close"] if isinstance(stock_raw.columns, pd.MultiIndex) else stock_raw
    stock_close = stock_close[CONSTITUENTS]
    stock_close.to_csv("Nifty50_constituents.csv")
    print(f"Saved Nifty50_constituents.csv ({len(stock_close)} rows)")


if __name__ == "__main__":
    main()
