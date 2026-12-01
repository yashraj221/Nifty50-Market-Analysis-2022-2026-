# Nifty50 Market Analysis (2022–2026)

## Overview
This repository accompanies my SSRN working paper (**Version 2.0**): *"Asymmetric Market Recovery in Nifty50: Comparing Cumulative Abnormal Returns Across Geopolitical and Political Shocks (2022–2024)"*.

It studies how Indian equities react to and recover from major macroeconomic shocks across 2021–2026, combining:
1. **Out-of-Sample Event Study (`[-125, -6]` estimation window)**: Replaces the v1.0 full-sample baseline with a clean 120-trading-day pre-event benchmark and formal parametric $t$-statistics and $p$-values across pre-event (`[-5, -1]`), event-day (`[0]`), post-event (`[+1, +5]`), and full (`[-5, +5]`) windows.
2. **GARCH(1,1) & EGARCH(1,1) Volatility Modeling via MLE**: Custom Maximum Likelihood estimation with numerical Hessian standard errors and a Likelihood Ratio test confirming significant asymmetric leverage ($\hat{\gamma} = -0.1477$, $p < 0.0001$).
3. **Cross-Sectional OLS Market Model**: Sector-level constituent analysis across 10 major Nifty50 stocks ($R_{i,t} = \alpha_i + \beta_i R_{m,t} + \epsilon_{i,t}$) comparing the 2022 Russia-Ukraine shock against the 2024 General Election shock.

## Data Source
- Source: `yfinance` (auto-adjusted daily prices)
- Index: Nifty50 (`^NSEI`), June 2021 – December 2025 (`1,135` trading days after return calculation, extending back to mid-2021 so the February 2022 event has a full 120-day pre-event estimation window)
- Constituents: `RELIANCE`, `TCS`, `INFY`, `HDFCBANK`, `BAJFINANCE`, `MARUTI`, `ICICIBANK`, `M&M`, `SUNPHARMA`, `LT`

## Repository Files
- `download_data.py`: Downloads `^NSEI` and the 10 Nifty50 constituent closing price series.
- `data_cleaning.py`: Sorts dates, handles 9 zero-volume entries via forward-fill, and calculates daily returns.
- `event_study.py`: Runs the 120-day pre-event Nifty50 event study ($t$-stats and $p$-values) and the cross-sectional OLS Market Model across constituents.
- `volatility_models.py`: Fits GARCH(1,1) and EGARCH(1,1) via Gaussian MLE, computes Fisher Information standard errors, and tests standardized event shocks.
- `AN.py` & `viz.py`: Monthly seasonality, volume correlation, and rolling volatility scripts from v1.0.
- `paper/Nifty50_Paper_v2.tex`: Full LaTeX source for Version 2.0 of the research paper.

## Key Empirical Results (Version 2.0)

### 1. Index-Level Event Study (`[-125, -6]` Benchmark)

| Event | Date | $AR_0$ | $t_{AR_0}$ ($p$-value) | $CAR_{[+1,+5]}$ | $t_{\text{Post}}$ ($p$-value) | $CAR_{[-5,+5]}$ | $t_{\text{Full}}$ ($p$-value) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Russia-Ukraine War | 2022-02-24 | -4.82% | -4.78 (< 0.001) | -0.16% | -0.07 (0.945) | -6.67% | -1.99 (0.048) |
| RBI Rate Hike | 2022-05-04 | -2.26% | -1.83 (0.070) | -2.91% | -1.06 (0.293) | -4.29% | -1.05 (0.297) |
| US Fed Rate Hike | 2022-06-15 | -0.22% | -0.17 (0.867) | -1.55% | -0.54 (0.591) | -5.77% | -1.36 (0.178) |
| Adani Crisis | 2023-01-25 | -1.32% | -1.58 (0.117) | -1.93% | -1.03 (0.304) | -3.25% | -1.17 (0.244) |
| Election Results | 2024-06-04 | -6.05% | -8.30 (< 0.001) | +5.57% | +3.42 (< 0.001) | +0.38% | +0.16 (0.874) |

- **Geopolitical persistence**: Russia-Ukraine caused a significant $-4.82\%$ event-day drop ($t = -4.78$) and a statistically significant 11-day cumulative loss of $-6.67\%$ ($p = 0.048$).
- **Political mean reversion**: The 2024 Election triggered an $-8.30\sigma$ crash on Day 0 ($-6.05\%$), followed by a statistically significant $+5.57\%$ rebound over `[+1, +5]` ($t = +3.42$, $p = 0.0009$), bringing the net 11-day `CAR` back to statistical neutrality ($+0.38\%$, $p = 0.874$).
- **Anticipation effect**: Around the June 2022 Fed hike, almost all damage happened before the announcement (`CAR[-5, -1] = -4.01%`), leaving Day 0 flat ($-0.22\%$, $p = 0.867$).

### 2. Conditional Volatility (GARCH & EGARCH MLE)
- **GARCH(1,1)**: $\hat{\omega} = 0.02177$, $\hat{\alpha} = 0.0973$ ($z=3.28$), $\hat{\beta} = 0.8752$ ($z=18.78$). Persistence $\hat{\alpha}+\hat{\beta} = 0.9725$ indicates slow decay of volatility clusters; implied unconditional daily volatility is `0.8892%` (`14.12%` annualized).
- **EGARCH(1,1)**: Leverage parameter $\hat{\gamma} = -0.1477$ ($z = -4.60$) confirms negative returns amplify volatility more than positive returns of equal size. A Likelihood Ratio test strongly favors EGARCH over symmetric GARCH ($\chi^2 = 15.80$, $p = 0.00007$).

## Visualizations

### Event Study CARs with 95% Confidence Bands
![Event Study](event_study.png)

### GARCH(1,1) vs. EGARCH(1,1) Volatility Clustering
![GARCH Volatility](garch_volatility.png)

### Cross-Sectional Constituent CAR Comparison
![Constituent Comparison](constituent_car_comparison.png)

### Historical Descriptive Plots (v1.0)
- ![Closing Price](price_trend.png)
- ![30-Day Rolling Volatility](rolling_volatility.png)
- ![Monthly Returns](monthly_returns.png)
- ![Monthly Volatility](monthly_volatility.png)
- ![Trading Volume](volume_trend.png)

## Research Paper
SSRN Working Paper: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7079358

## How to Run
```bash
pip install -r requirements.txt
python download_data.py
python data_cleaning.py
python event_study.py --no-show
python volatility_models.py --no-show
```

## Author
Yashraj Sunil Patil
