# Forecasting S&P 500 Volatility: HAR vs Machine Learning, with Market Regimes

University project for Advanced Data Analysis (ADA).

## Research question

Using only information known at the close of day *t*, can gradient boosting and an LSTM forecast the S&P 500's average daily volatility over the next 5 trading days (*t+1* to *t+5*) more accurately than a HAR baseline? Does adding a market-regime label (calm, normal, crisis) improve the forecasts, especially in high-volatility periods?

## Method (short)

| Step | What |
| --- | --- |
| Volatility | Parkinson estimator from daily high and low (^GSPC); Garman-Klass from 2014 on as a robustness check |
| Target | Average daily Parkinson volatility over the next 5 trading days |
| Baseline | HAR: linear regression on 1-, 5- and 22-day averages of past volatility |
| Baseline + regime | HAR + regime dummies (normal, crisis; calm = reference) |
| ML models | Gradient boosting; LSTM with about 20 days of input |
| Features | Past volatility (1/5/22 days), VIX, returns (1/5/22 days), 10y-2y Treasury spread |
| Regimes | Gaussian mixture (GMM) on volatility and VIX, fitted on past data only |
| Evaluation | Walk-forward, train from 1990, test each year 2010-2025, 5-day gap between train and test |
| Metrics | RMSE, MAE, Diebold-Mariano tests (HAC variance), overall and by regime |

## Repository layout

```
data/
  raw/          FRED downloads (VIXCLS, T10Y2Y)
  processed/    merged daily dataset built by the notebooks
notebooks/      Colab notebooks, numbered in run order
src/            reusable Python functions
results/
  figures/      plots
  tables/       metric tables
paper/          report drafts
```

## Data

- S&P 500 (^GSPC) daily OHLC: downloaded in `notebooks/01_sp500_volatility_target.ipynb` with `yfinance`.
- VIX (VIXCLS) and 10-year minus 2-year Treasury spread (T10Y2Y): Federal Reserve Bank of St. Louis, FRED, downloaded 2026-10-26. Holiday blanks are forward-filled.

## How to run

Open the notebooks in Google Colab in numeric order. Each notebook installs what it needs.

## Limitations

Range-based estimators (Parkinson, Garman-Klass) ignore overnight jumps and are noisier than realized volatility from intraday data. Yahoo's S&P 500 open prices before 2014 are often a copy of the previous day's close, so Garman-Klass is only used from 2014 on.
