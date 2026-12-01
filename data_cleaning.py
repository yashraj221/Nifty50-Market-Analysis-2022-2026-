"""
Clean raw Nifty50 index and constituent price CSVs and compute daily returns.
"""

import numpy as np
import pandas as pd


def main() -> None:
    df = pd.read_csv("Nifty50.csv", parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # Replace zero trading volume entries with NaN and forward-fill
    zero_vol_count = int((df["Volume"] == 0).sum())
    df["Volume"] = df["Volume"].replace(0, np.nan).ffill()
    df["Daily_Return"] = df["Close"].pct_change()
    df = df.dropna(subset=["Daily_Return"]).reset_index(drop=True)

    df.to_csv("Nifty50_cleaned.csv", index=False)
    print(f"Cleaned Nifty50_cleaned.csv saved: {df.shape} (zero volumes fixed: {zero_vol_count})")

    stocks = pd.read_csv("Nifty50_constituents.csv", parse_dates=["Date"])
    stocks = stocks.sort_values("Date").ffill().dropna().reset_index(drop=True)
    stocks.to_csv("Nifty50_constituents_cleaned.csv", index=False)
    print(f"Cleaned Nifty50_constituents_cleaned.csv saved: {stocks.shape}")


if __name__ == "__main__":
    main()
