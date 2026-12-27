# Forecasting S&P 500 Volatility: HAR vs Machine Learning, with Market Regimes

This project tests whether gradient boosting and an LSTM forecast the S&P 500's average daily volatility over the next 5 trading days more accurately than a HAR baseline, using only information known at the close of the day.
It also tests whether adding a market-regime label (calm, normal, crisis) improves the forecasts, especially in high-volatility periods.

- **Paper:** [paper/paper.pdf](paper/paper.pdf)
- **Video (about 15 minutes):** [Watch the presentation](https://drive.google.com/file/d/12Kq_8K_wc3f4vqMpOSHTN1_U67dINv7k/view?usp=sharing)

## Installation

Python 3.12 with Jupyter. From the project folder:

```
pip install -r requirements.txt
```

On Nuvolos this can take 20 to 30 minutes, because it replaces the installed TensorFlow. It also prints a version warning about packages that this project does not use (`gpflow`, `tf-keras`, `nuvolos-odbc`), which can be ignored.

## What to run

Run the notebooks in `notebooks/` in this order, each one from top to bottom (Restart Kernel and Run All Cells). Each notebook saves what the next one loads.

| Notebook | What it does |
| --- | --- |
| `01_sp500_volatility_target` | Downloads S&P 500 prices, computes daily volatility and the 5-day target |
| `02_merge_fred` | Adds the VIX and the 10-year minus 2-year Treasury spread |
| `03_features` | Builds the model inputs and tests them for look-ahead |
| `04_explore` | Descriptive figures and tables |
| `05_walkforward_har` | Walk-forward split and the HAR baseline |
| `06_boosting` | Gradient boosting |
| `07_regimes` | Market regimes, HAR + regime dummies, boosting + regime |
| `08_lstm` | LSTM with and without the regime |
| `09_evaluation` | Final errors, Diebold-Mariano tests and figures |
| `10_har_extended` | Is it the model or the information? HAR with more inputs, boosting and LSTM without the VIX, and two practical examples (Value-at-Risk and volatility targeting) |

`notebooks/helpers.py` holds the settings and functions that several notebooks share.

## Running time and outputs

The full run takes about one and a half hours on Nuvolos (1 CPU, no GPU): notebook 08 takes about 48 minutes, notebook 10 about 30 minutes, notebooks 06 and 07 about 1.5 minutes each, and the others a few seconds. No hardware beyond Nuvolos is needed. The saved results in `results/` come from that run. Boosting and LSTM results can differ slightly on other hardware or package versions.

- `results/forecasts/`: the forecasts of every model for every test day, 2010 to 2025
- `results/tables/`: all tables
- `results/figures/`: all figures

Notebooks 08 and 10 save each finished LSTM test year in `results/forecasts/lstm_by_year/` and `results/forecasts/lstm_novix_by_year/`, and skip finished years when they are run again. Delete these folders to train from zero.

## Data sources and licences

- **S&P 500 (^GSPC), daily open, high, low, close:** Yahoo Finance, downloaded by notebook 01 with `yfinance`, 1990 to 30 September 2026. The prices are not included in this repository, because Yahoo's terms limit redistribution. Notebook 01 downloads them.
- **VIX (VIXCLS):** Chicago Board Options Exchange, CBOE Volatility Index: VIX [VIXCLS], retrieved from FRED, Federal Reserve Bank of St. Louis, https://fred.stlouisfed.org/series/VIXCLS, October 26, 2026. Copyright, 2016, Chicago Board Options Exchange, Inc. Reprinted with permission.
- **10-year minus 2-year Treasury spread (T10Y2Y):** Federal Reserve Bank of St. Louis, 10-Year Treasury Constant Maturity Minus 2-Year Treasury Constant Maturity [T10Y2Y], retrieved from FRED, https://fred.stlouisfed.org/series/T10Y2Y, October 26, 2026.

Both FRED files are in `data/raw/`.

## Limitations

Daily volatility is estimated from the daily high and low (Parkinson), which ignores overnight moves and is noisier than realised volatility from intraday data. Yahoo's S&P 500 open prices before 2014 are often a copy of the previous day's close, so the Garman-Klass estimator, which needs the open, is computed for comparison only and no model uses it.
