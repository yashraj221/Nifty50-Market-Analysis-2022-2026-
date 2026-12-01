"""
GARCH(1,1) and EGARCH(1,1) Conditional Volatility Estimation via MLE.

Fits Gaussian Maximum Likelihood models from scratch using scipy.optimize,
computes Fisher Information standard errors from the numerical Hessian, runs
a Likelihood Ratio test for asymmetric leverage, and plots annualized
conditional volatility across the 2022-2026 shock regimes.
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import chi2

EVENTS = {
    "Russia-Ukraine\n(Feb 2022)": "2022-02-24",
    "RBI Hike\n(May 2022)": "2022-05-04",
    "US Fed Hike\n(Jun 2022)": "2022-06-15",
    "Adani Crisis\n(Jan 2023)": "2023-01-25",
    "Election 2024\n(Jun 2024)": "2024-06-04",
}


def numerical_hessian(func, params: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Central-difference Hessian of negative log-likelihood for Fisher SEs."""
    k = len(params)
    H = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        for j in range(i, k):
            ei = np.zeros(k)
            ej = np.zeros(k)
            ei[i] = eps
            ej[j] = eps
            if i == j:
                f_plus = func(params + ei)
                f_mid = func(params)
                f_minus = func(params - ei)
                H[i, i] = (f_plus - 2.0 * f_mid + f_minus) / (eps ** 2)
            else:
                f_pp = func(params + ei + ej)
                f_pm = func(params + ei - ej)
                f_mp = func(params - ei + ej)
                f_mm = func(params - ei - ej)
                val = (f_pp - f_pm - f_mp + f_mm) / (4.0 * eps ** 2)
                H[i, j] = val
                H[j, i] = val
    return H


def garch11_variance(params: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """Compute conditional variance series sigma_t^2 for GARCH(1,1)."""
    omega, alpha, beta = params
    T = len(eps)
    sig2 = np.empty(T, dtype=np.float64)
    sig2[0] = np.var(eps)
    for t in range(1, T):
        sig2[t] = omega + alpha * (eps[t - 1] ** 2) + beta * sig2[t - 1]
    return sig2


def fit_garch11(eps: np.ndarray) -> dict:
    """Fit GARCH(1,1) via Gaussian MLE."""

    def nll(params: np.ndarray) -> float:
        omega, alpha, beta = params
        if omega <= 1e-6 or alpha < 0.0 or beta < 0.0 or (alpha + beta) >= 0.999:
            return 1e10
        sig2 = garch11_variance(params, eps)
        if np.any(sig2 <= 0):
            return 1e10
        return float(0.5 * np.sum(np.log(2.0 * np.pi) + np.log(sig2) + (eps ** 2) / sig2))

    x0 = np.array([0.03, 0.08, 0.88])
    res_nm = minimize(nll, x0, method="Nelder-Mead", options={"maxiter": 6000, "xatol": 1e-8})
    res = minimize(nll, res_nm.x, method="BFGS")

    params = res.x
    H = numerical_hessian(nll, params, eps=1e-5)
    cov = np.linalg.pinv(H)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-12))

    sig2 = garch11_variance(params, eps)
    omega, alpha, beta = params
    persistence = alpha + beta
    uncond_daily_vol = np.sqrt(omega / (1.0 - persistence))

    return {
        "params": params,
        "se": se,
        "loglik": -float(res.fun),
        "sigma": np.sqrt(sig2),
        "persistence": persistence,
        "uncond_daily_vol": uncond_daily_vol,
    }


def egarch11_variance(params: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """Compute conditional variance series sigma_t^2 for Nelson (1991) EGARCH(1,1)."""
    omega, alpha, gamma, beta = params
    T = len(eps)
    log_sig2 = np.empty(T, dtype=np.float64)
    log_sig2[0] = np.log(np.var(eps))
    c = np.sqrt(2.0 / np.pi)
    for t in range(1, T):
        sig_prev = np.exp(0.5 * log_sig2[t - 1])
        z_prev = eps[t - 1] / sig_prev
        log_sig2[t] = omega + alpha * (abs(z_prev) - c) + gamma * z_prev + beta * log_sig2[t - 1]
    return np.exp(log_sig2)


def fit_egarch11(eps: np.ndarray) -> dict:
    """Fit EGARCH(1,1) via Gaussian MLE."""

    def nll(params: np.ndarray) -> float:
        omega, alpha, gamma, beta = params
        if abs(beta) >= 0.999 or alpha < 0.0:
            return 1e10
        sig2 = egarch11_variance(params, eps)
        if np.any(sig2 <= 0) or np.any(~np.isfinite(sig2)):
            return 1e10
        return float(0.5 * np.sum(np.log(2.0 * np.pi) + np.log(sig2) + (eps ** 2) / sig2))

    x0 = np.array([-0.05, 0.25, -0.12, 0.90])
    res_nm = minimize(nll, x0, method="Nelder-Mead", options={"maxiter": 8000, "xatol": 1e-8})
    res = minimize(nll, res_nm.x, method="BFGS")

    params = res.x
    H = numerical_hessian(nll, params, eps=1e-5)
    cov = np.linalg.pinv(H)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    sig2 = egarch11_variance(params, eps)

    return {
        "params": params,
        "se": se,
        "loglik": -float(res.fun),
        "sigma": np.sqrt(sig2),
    }


def main(show_plots: bool = True) -> None:
    df = pd.read_csv("Nifty50_cleaned.csv", parse_dates=["Date"])
    returns_pct = df["Daily_Return"].to_numpy(dtype=np.float64) * 100.0
    mu = float(np.mean(returns_pct))
    eps = returns_pct - mu

    garch = fit_garch11(eps)
    egarch = fit_egarch11(eps)

    lr_stat = 2.0 * (egarch["loglik"] - garch["loglik"])
    lr_pval = float(chi2.sf(lr_stat, df=1))

    print("=== GARCH(1,1) MLE Results (Daily Returns in %) ===")
    names_g = ["omega", "alpha", "beta"]
    for name, val, se in zip(names_g, garch["params"], garch["se"]):
        print(f"  {name:<8s}: {val:8.5f}  (SE = {se:.5f}, z = {val/se:.2f})")
    print(f"  Persistence (alpha + beta) : {garch['persistence']:.4f}")
    print(f"  Unconditional Daily Vol    : {garch['uncond_daily_vol']:.4f}% "
          f"(Annualized: {garch['uncond_daily_vol'] * np.sqrt(252):.2f}%)")
    print(f"  Log-Likelihood             : {garch['loglik']:.2f}")

    print("\n=== EGARCH(1,1) MLE Results (Daily Returns in %) ===")
    names_e = ["omega", "alpha", "gamma", "beta"]
    for name, val, se in zip(names_e, egarch["params"], egarch["se"]):
        print(f"  {name:<8s}: {val:8.5f}  (SE = {se:.5f}, z = {val/se:.2f})")
    print(f"  Log-Likelihood             : {egarch['loglik']:.2f}")
    print(f"  LR Test (EGARCH vs GARCH)  : chi2 = {lr_stat:.2f}, p = {lr_pval:.6f}")

    df["GARCH_Vol_Pct"] = garch["sigma"]
    df["GARCH_Ann_Vol_Pct"] = garch["sigma"] * np.sqrt(252.0)
    df["EGARCH_Ann_Vol_Pct"] = egarch["sigma"] * np.sqrt(252.0)

    print("\n=== Event-Day Conditional Volatility & Standardized Shocks ===")
    for label, date_str in EVENTS.items():
        idx = df["Date"].searchsorted(pd.to_datetime(date_str))
        dt = df.loc[idx, "Date"].date()
        r0 = df.loc[idx, "Daily_Return"] * 100.0
        sig_forecast = df.loc[idx, "GARCH_Vol_Pct"]      # Forecast entering Event Day t
        sig_post = df.loc[idx + 1, "GARCH_Vol_Pct"]      # Post-shock volatility at t+1
        z0 = (r0 - mu) / sig_forecast
        clean_label = label.replace("\n", " ")
        print(f"  {clean_label:<28s} | {dt} | r0={r0:6.2f}% | sigma_t={sig_forecast:.2f}% -> sigma_t+1={sig_post:.2f}% | z0={z0:.2f}")

    # Plot annualized conditional volatility
    fig, ax = plt.subplots(figsize=(13, 5.8))
    ax.plot(df["Date"], df["GARCH_Ann_Vol_Pct"], color="navy", linewidth=1.2, label="GARCH(1,1) Annualized Volatility (%)")
    ax.plot(df["Date"], df["EGARCH_Ann_Vol_Pct"], color="darkorange", linewidth=1.0, alpha=0.82, label="EGARCH(1,1) Annualized Volatility (%)")

    label_y_fractions = [0.96, 0.80, 0.65, 0.88, 0.90]
    y_max = max(float(df["EGARCH_Ann_Vol_Pct"].max()), float(df["GARCH_Ann_Vol_Pct"].max())) * 1.08
    ax.set_ylim(bottom=5.0, top=y_max)

    for (label, date_str), y_frac in zip(EVENTS.items(), label_y_fractions):
        dt = pd.to_datetime(date_str)
        ax.axvline(dt, color="crimson", linestyle="--", alpha=0.75, linewidth=1.1)
        ax.text(
            dt,
            y_max * y_frac,
            f" {label.replace(chr(10), ' ')}",
            fontsize=8.0,
            color="crimson",
            fontweight="bold",
            va="top",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.75),
        )

    ax.set_title("Nifty50 Conditional Volatility Clustering: GARCH(1,1) vs. EGARCH(1,1) (2021-2026)", fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Annualized Volatility (%)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig("garch_volatility.png", dpi=300)
    if show_plots:
        plt.show()
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit GARCH(1,1) & EGARCH(1,1) on Nifty50")
    parser.add_argument("--no-show", action="store_true", help="Save figures without displaying GUI windows")
    args = parser.parse_args()
    main(show_plots=not args.no_show)
