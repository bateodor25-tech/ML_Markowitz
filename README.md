# ML_Markowitz: fundamental scoring and ML expected returns in a Markowitz portfolio

[![CI](https://github.com/bateodor25-tech/ML_Markowitz/actions/workflows/ci.yml/badge.svg)](https://github.com/bateodor25-tech/ML_Markowitz/actions/workflows/ci.yml)

Classic Markowitz optimisation needs expected returns (μ), and historical averages are
a noisy estimate of them. This thesis project tests an alternative: predict next-quarter
returns from fundamental scores with Random Forest and XGBoost, and use the predictions
as μ in a maximum-Sharpe portfolio.

It runs from raw data to figures in five notebooks. All portfolios hold the same ten US
stocks, chosen by a value and growth score, so they differ only in their weights.

*Research and learning project. Not investment advice.*

## Main result

![Cumulative returns, January 2025 to March 2026](docs/cumulative_returns.png)

From the saved outputs of `04_portfolio_construction.ipynb` (2025-01-02 to 2026-03-04,
301 daily returns, risk-free rate 4%, no trading costs):

| Portfolio | Total return | Annual return | Volatility | Sharpe | Max drawdown |
|---|---|---|---|---|---|
| SPY | 18.56% | 15.32% | 18.27% | 0.62 | -18.76% |
| Equal weight | 51.88% | 41.89% | 21.79% | 1.74 | -14.71% |
| Markowitz, historical μ | 44.60% | 36.17% | 23.12% | 1.39 | -14.79% |
| Markowitz, Random Forest μ | 60.42% | 48.54% | 19.61% | 2.27 | -6.62% |
| Markowitz, XGBoost μ | 38.80% | 31.59% | 18.35% | 1.50 | -6.91% |

**This does not show that ML improves the portfolio**, for three reasons:

1. **The return models have no measured skill.** On the 2022-2023 validation set, R² is
   -0.083 for Random Forest and -0.238 for XGBoost. Both predict worse than a constant
   equal to the validation mean.
2. **The differences are within noise.** Over 301 days, the standard error of each Sharpe
   ratio is about 0.92 (iid approximation, `sharpe_standard_error` in `src/portfolio.py`).
   The gap between Random Forest and equal weight is 0.53. The other ML portfolio,
   XGBoost, trails equal weight.
3. **The stock selection uses information from the future.** See the limitations below.
   This affects all four stock portfolios and their lead over SPY.

These figures cannot be recomputed from this repository alone: they need SimFin and
Yahoo data that is not included.

## Pipeline

| Notebook | Does | Reads | Writes |
|---|---|---|---|
| `01_data_download` | SimFin quarterly fundamentals, Yahoo prices, sector filter | SimFin and Yahoo | `data/raw/`, `sector_map.csv`, `universe_tickers.csv` |
| `02_scoring` | Trailing 12-month indicators, sector-relative scores, ML dataset | `data/raw/`, `sector_map.csv` | `scores_final.csv`, `ml_dataset.csv` |
| `03_ml_mu_estimator` | Trains Random Forest and XGBoost, predicts μ for Q4 2024 | `ml_dataset.csv` | `mu_predictions_q4_2024.csv`, `ml_metrics.csv`, `feature_importance.csv` |
| `04_portfolio_construction` | Top 10 selection, weights, backtest, metrics | scores, μ predictions, prices | `portfolio_*.csv`, `performance_metrics.csv` |
| `05_figures` | Six figures | outputs of 03 and 04 | `outputs/figures/` |

```
├── notebooks/            01 to 05, run in order (text and comments in Romanian)
├── src/portfolio.py      Optimiser, portfolio returns, metrics (used by notebook 04)
├── tests/                Unit tests and an end-to-end run on synthetic data
├── docs/                 Figure shown above
├── data/, outputs/       Created by notebook 01, not committed
```

## Method

**Universe.** US companies in SimFin, without Financial Services, Real Estate and
Utilities, with a market value of at least $5 billion: 372 companies.

**Score.** Half value, half growth. Each indicator is a percentile rank within sector and
quarter.

- Value: Graham upside, price-to-book, price-to-sales.
- Growth: 3-year revenue growth, free cash flow growth, return on equity.

**Expected returns.** Features are the six scores and their change from the previous
quarter. The target is the next quarter's return.

| | Observations |
|---|---|
| Training: Q4 2019 to Q4 2021 | 1,831 |
| Validation: 2022 to 2023 | 2,009 |
| Prediction: Q4 2024 | 271 companies |

The notebooks call the training period "2016-2021". The 3-year growth indicator removes
everything before Q4 2019, so the models only saw nine quarters, dominated by the 2020-2021
rebound (average return 7.4% per quarter).

**Optimisation.** Maximum Sharpe with SLSQP, weights between 2% and 20%, no short
positions, covariance from 2023-2024 daily returns. Quarterly predictions are multiplied
by 4.

## Limitations

**Look-ahead in the fundamentals.** Accounts for quarter *t* are combined with the price on
the last day of quarter *t*, and the portfolio is bought on 2025-01-02 using Q4 2024
accounts. Companies publish weeks after the quarter ends, so a real investor could not have
had these numbers. SimFin provides a `Publish Date`, which is not used. Later restatements
may also be included.

**Survivorship and data availability.** Prices for 1,399 of 4,908 tickers failed to
download: most are reported as possibly delisted, and 161 failed only because Yahoo limited
the request rate. Tickers with more than 20% missing prices between 2013 and March 2026 were also
dropped. The Q4 2024 selection is therefore drawn almost entirely from companies that
were still listed in 2026.

**A backtest, not a forward test.** The figures say "Forward Testing", but the notebooks were
run in March 2026 for a period starting in January 2025. There is one selection date, ten
stocks and 14 months of returns.

**Known issues in the code.** These are not fixed because every saved result depends on
them, and the results cannot be regenerated without the source data:

- `FCF_Growth` is computed as `now / abs(before) - 1`. When the earlier value is negative
  the sign is wrong: going from -10 to +5 gives -0.5. It should be
  `(now - before) / abs(before)`.
- Fiscal quarters are matched to calendar quarters, which misaligns companies whose
  fiscal year does not end in December.
- `rolling(4)` and `shift(4)` count rows, so gaps in the quarterly data go unnoticed.
- Ratios use dividend-adjusted prices, which understate past prices.
- Outlier limits per sector are computed over all years together.

**Portfolio returns.** Weights are constant, which means free daily rebalancing. Trading
costs, spreads and taxes are ignored. Sortino uses a non-standard downside measure (see
`calculate_metrics`). The saved betas are too high by a factor of 301/300. This is fixed in
`src/portfolio.py`, but the saved outputs are from before the fix.

## Setup

Python 3.11 to 3.13 (tested).

```bash
git clone https://github.com/bateodor25-tech/ML_Markowitz.git
cd ML_Markowitz
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest                                               # no network or key needed

export SIMFIN_API_KEY=your_key                       # PowerShell: $env:SIMFIN_API_KEY = "your_key"
cd notebooks && jupyter lab
```

A free key is available from [SimFin](https://www.simfin.com/). Notebook 01 takes 15 to 25
minutes. A new run will not match the figures above exactly: the end date is today, and
the sources change over time.

## Possible next steps

1. Match fundamentals to prices by `Publish Date`, and fix `FCF_Growth`.
2. Rebalance every quarter over several years, so that conclusions rest on more than one
   selection date.
3. Compare the predicted μ with simple benchmarks (zero, sector mean, shrinkage) by rank
   correlation before using it in the optimiser.
4. Add trading costs and a source of prices that includes delisted companies.

## Author

[bateodor25-tech](https://github.com/bateodor25-tech)
