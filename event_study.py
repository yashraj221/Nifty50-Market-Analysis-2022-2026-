"""
Econometric Event Study on Nifty50 (^NSEI) and Constituent Stocks.

Upgrades v1.0 by:
1. Replacing full-sample look-ahead mean with a clean 120-trading-day
   pre-event estimation window [-125, -6].
2. Computing parametric t-statistics and two-sided p-values across
   AR_0, pre-event CAR[-5, -1], post-event CAR[+1, +5], and CAR[-5, +5].
3. Running a cross-sectional OLS Market Model (R_i,t = alpha_i + beta_i R_m,t + eps)
   across 10 major Nifty50 constituents for the Russia-Ukraine vs. 2024 Election shocks.
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import t as student_t

EVENTS = {
    "Russia-Ukraine War": "2022-02-24",
    "RBI Rate Hike": "2022-05-04",
    "US Fed Rate Hike": "2022-06-15",
    "Adani Crisis": "2023-01-25",
    "Election Results": "2024-06-04",
}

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

EST_START_OFFSET = 125
EST_END_OFFSET = 6  # [-125, -6] -> 120 trading days
EVENT_WINDOW = 5    # [-5, +5] -> 11 trading days


def run_index_event_study(df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Run out-of-sample [-125, -6] pre-event study on Nifty50 index."""
    results = {}
    summary_rows = []
    dof = (EST_START_OFFSET - EST_END_OFFSET + 1) - 1  # 119 dof for mean model

    for name, date_str in EVENTS.items():
        target_dt = pd.to_datetime(date_str)
        idx = int(df["Date"].searchsorted(target_dt))
        if idx < EST_START_OFFSET or idx + EVENT_WINDOW >= len(df):
            raise ValueError(f"Insufficient history around {name} ({date_str})")

        est_returns = df.iloc[idx - EST_START_OFFSET : idx - EST_END_OFFSET + 1]["Daily_Return"].to_numpy()
        mu_hat = float(np.mean(est_returns))
        s_eps = float(np.std(est_returns, ddof=1))

        win_df = df.iloc[idx - EVENT_WINDOW : idx + EVENT_WINDOW + 1].copy().reset_index(drop=True)
        win_df["Day"] = np.arange(-EVENT_WINDOW, EVENT_WINDOW + 1)
        win_df["AR"] = win_df["Daily_Return"] - mu_hat
        win_df["CAR"] = win_df["AR"].cumsum()
        # 95% pointwise confidence interval for cumulative abnormal return from Day -5
        steps = np.arange(1, len(win_df) + 1)
        crit = float(student_t.ppf(0.975, df=dof))
        win_df["CAR_CI95"] = crit * s_eps * np.sqrt(steps)

        ar0 = float(win_df.loc[win_df["Day"] == 0, "AR"].iloc[0])
        car_pre = float(win_df.loc[win_df["Day"] <= -1, "AR"].sum())
        car_post = float(win_df.loc[win_df["Day"] >= 1, "AR"].sum())
        car_full = float(win_df["AR"].sum())

        # Parametric t-statistics & two-sided p-values
        t_ar0 = ar0 / s_eps
        t_pre = car_pre / (np.sqrt(5.0) * s_eps)
        t_post = car_post / (np.sqrt(5.0) * s_eps)
        t_full = car_full / (np.sqrt(11.0) * s_eps)

        p_ar0 = float(2.0 * student_t.sf(abs(t_ar0), df=dof))
        p_pre = float(2.0 * student_t.sf(abs(t_pre), df=dof))
        p_post = float(2.0 * student_t.sf(abs(t_post), df=dof))
        p_full = float(2.0 * student_t.sf(abs(t_full), df=dof))

        results[name] = win_df
        summary_rows.append({
            "Event": name,
            "Date": str(df.loc[idx, "Date"].date()),
            "Est_Mean_Pct": mu_hat * 100.0,
            "Est_Std_Pct": s_eps * 100.0,
            "CAR_Pre_Pct": car_pre * 100.0,
            "t_Pre": t_pre,
            "p_Pre": p_pre,
            "AR0_Pct": ar0 * 100.0,
            "t_AR0": t_ar0,
            "p_AR0": p_ar0,
            "CAR_Post_Pct": car_post * 100.0,
            "t_Post": t_post,
            "p_Post": p_post,
            "CAR_Full_Pct": car_full * 100.0,
            "t_Full": t_full,
            "p_Full": p_full,
        })

    return results, pd.DataFrame(summary_rows)


def run_constituent_ols_study(df_index: pd.DataFrame, df_stocks: pd.DataFrame) -> pd.DataFrame:
    """
    Estimate OLS Market Model R_i,t = alpha_i + beta_i R_m,t + eps_i,t over [-125, -6]
    across 10 major Nifty50 constituents for Russia-Ukraine War vs. Election 2024.
    """
    merged = pd.merge(
        df_index[["Date", "Daily_Return"]].rename(columns={"Daily_Return": "MKT"}),
        df_stocks,
        on="Date",
        how="inner",
    ).sort_values("Date").reset_index(drop=True)

    stock_returns = merged[CONSTITUENTS].pct_change()
    stock_returns["Date"] = merged["Date"]
    stock_returns["MKT"] = merged["MKT"]
    stock_returns = stock_returns.dropna().reset_index(drop=True)

    target_events = {
        "Russia-Ukraine War": "2022-02-24",
        "Election Results": "2024-06-04",
    }

    rows = []
    dof = 120 - 2  # 118 dof for 2-parameter OLS Market Model

    for event_name, date_str in target_events.items():
        idx = int(stock_returns["Date"].searchsorted(pd.to_datetime(date_str)))
        est_slice = stock_returns.iloc[idx - EST_START_OFFSET : idx - EST_END_OFFSET + 1]
        win_slice = stock_returns.iloc[idx - EVENT_WINDOW : idx + EVENT_WINDOW + 1]

        rm_est = est_slice["MKT"].to_numpy(dtype=np.float64)
        X = np.column_stack([np.ones(len(rm_est)), rm_est])
        XtX_inv = np.linalg.inv(X.T @ X)

        rm_win = win_slice["MKT"].to_numpy(dtype=np.float64)

        for ticker in CONSTITUENTS:
            ri_est = est_slice[ticker].to_numpy(dtype=np.float64)
            beta_hat = XtX_inv @ (X.T @ ri_est)
            alpha_i, beta_i = float(beta_hat[0]), float(beta_hat[1])

            resid = ri_est - (alpha_i + beta_i * rm_est)
            s_eps = float(np.sqrt(np.sum(resid ** 2) / dof))

            ri_win = win_slice[ticker].to_numpy(dtype=np.float64)
            ar_win = ri_win - (alpha_i + beta_i * rm_win)
            ar0 = float(ar_win[EVENT_WINDOW])
            car_full = float(np.sum(ar_win))
            t_ar0 = ar0 / s_eps
            t_car = car_full / (np.sqrt(11.0) * s_eps)

            rows.append({
                "Event": event_name,
                "Ticker": ticker.replace(".NS", ""),
                "Alpha_bps": alpha_i * 10000.0,
                "Beta": beta_i,
                "AR0_Pct": ar0 * 100.0,
                "t_AR0": t_ar0,
                "CAR_Pct": car_full * 100.0,
                "t_CAR": t_car,
                "p_CAR": float(2.0 * student_t.sf(abs(t_car), df=dof)),
            })

    return pd.DataFrame(rows)


def plot_index_event_study(results: dict, show: bool) -> None:
    """Plot CAR trajectories with 95% confidence bands across the 5 events."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    axes = axes.flatten()

    for i, (event_name, win_df) in enumerate(results.items()):
        ax = axes[i]
        days = win_df["Day"]
        car = win_df["CAR"] * 100.0
        ci = win_df["CAR_CI95"] * 100.0

        ax.plot(days, car, color="navy", linewidth=2.2, marker="o", markersize=4.5, label="CAR (%)")
        ax.fill_between(days, car - ci, car + ci, color="steelblue", alpha=0.18, label="95% CI")
        ax.axvline(0, color="crimson", linestyle="--", linewidth=1.4, label="Event Day")
        ax.axhline(0, color="gray", linestyle=":", linewidth=1.0)

        ax.set_title(event_name, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Trading Days Relative to Event")
        ax.set_ylabel("Cumulative Abnormal Return (%)")
        ax.legend(fontsize=7.5, loc="best")
        ax.grid(True, alpha=0.25)

    axes[5].set_visible(False)
    plt.suptitle(
        "Nifty50 Cumulative Abnormal Returns ([-125, -6] Pre-Event Benchmark, 95% CI)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig("event_study.png", dpi=300)
    if show:
        plt.show()
    plt.close()


def plot_constituent_comparison(ols_df: pd.DataFrame, show: bool) -> None:
    """Plot cross-sectional constituent CAR[-5, +5] comparing 2022 War vs 2024 Election."""
    war = ols_df[ols_df["Event"] == "Russia-Ukraine War"].set_index("Ticker")["CAR_Pct"]
    elec = ols_df[ols_df["Event"] == "Election Results"].set_index("Ticker")["CAR_Pct"]
    tickers = war.index.tolist()
    x = np.arange(len(tickers))
    width = 0.36

    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.bar(x - width / 2, war.values, width, label="Russia-Ukraine War (Feb 2022)", color="firebrick", alpha=0.85)
    ax.bar(x + width / 2, elec.values, width, label="Election Results (Jun 2024)", color="royalblue", alpha=0.85)
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(tickers, rotation=35, ha="right")
    ax.set_ylabel("Market-Model CAR[-5, +5] (%)")
    ax.set_title("Cross-Sectional OLS Market-Model CAR Across Nifty50 Constituents", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig("constituent_car_comparison.png", dpi=300)
    if show:
        plt.show()
    plt.close()


def main(show_plots: bool = True) -> None:
    df_index = pd.read_csv("Nifty50_cleaned.csv", parse_dates=["Date"])
    df_stocks = pd.read_csv("Nifty50_constituents_cleaned.csv", parse_dates=["Date"])

    results, summary_df = run_index_event_study(df_index)
    print("=== Index-Level Event Study Summary ([-125, -6] Estimation Window) ===")
    print(summary_df.round(4).to_string(index=False))

    ols_df = run_constituent_ols_study(df_index, df_stocks)
    print("\n=== Cross-Sectional OLS Market Model (10 Constituents) ===")
    print(ols_df.round(3).to_string(index=False))

    plot_index_event_study(results, show_plots)
    plot_constituent_comparison(ols_df, show_plots)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Nifty50 Event Study v2.0")
    parser.add_argument("--no-show", action="store_true", help="Save figures without displaying GUI windows")
    args = parser.parse_args()
    main(show_plots=not args.no_show)
