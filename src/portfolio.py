"""Portfolio optimisation and performance metrics used by notebook 04."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252


def markowitz_max_sharpe(tickers, prices, mu_override=None, risk_free=0.04,
                         start=None, end=None, bounds=(0.02, 0.20)):
    """Long-only maximum-Sharpe weights.

    Covariance always comes from daily returns in [start, end]. Expected returns
    are the historical annualised means, or `mu_override` ({ticker: annual mu}).
    A ticker missing from `mu_override` falls back to its historical mean.

    Returns (weights, expected_return, volatility, sharpe), all in-sample.
    """
    calibration = prices.loc[start:end, tickers].dropna(how="all")
    returns = calibration.pct_change().dropna()
    names = returns.columns.tolist()
    n = len(names)
    if len(returns) < 2:
        raise ValueError("not enough overlapping price history to estimate a covariance")
    if not n * bounds[0] <= 1 <= n * bounds[1]:
        raise ValueError(f"bounds {bounds} cannot sum to 1 with {n} assets")

    sigma = (returns.cov() * TRADING_DAYS).to_numpy()
    mu = returns.mean() * TRADING_DAYS
    if mu_override is not None:
        mu = pd.Series({t: mu_override.get(t, mu[t]) for t in names})
    mu = mu.to_numpy()

    def stats(w):
        ret = w @ mu
        vol = np.sqrt(w @ sigma @ w)
        return ret, vol, (ret - risk_free) / vol

    result = minimize(
        lambda w: -stats(w)[2], np.full(n, 1 / n), method="SLSQP",
        bounds=[bounds] * n,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1},
        options={"maxiter": 1000, "ftol": 1e-9},
    )
    if not result.success:
        raise RuntimeError(f"max-Sharpe optimisation failed: {result.message}")
    return (dict(zip(names, result.x)), *stats(result.x))


def portfolio_returns(returns, weights):
    """Daily returns at constant weights: rebalanced every day, no trading costs.

    Missing returns count as 0. Tickers without a return column are dropped and
    the remaining weights are rescaled to sum to 1.
    """
    held = [t for t, w in weights.items() if t in returns.columns and w > 0]
    w = np.array([weights[t] for t in held])
    return returns[held].fillna(0) @ (w / w.sum())


def calculate_metrics(returns, benchmark, risk_free=0.04):
    """Annualised performance of a daily return series against a benchmark.

    Sortino uses the standard deviation of the returns below the daily risk-free
    rate. That is smaller than the usual downside deviation, so the ratio is not
    comparable with other sources.
    """
    r, b = returns.dropna().align(benchmark.dropna(), join="inner")
    total = (1 + r).prod() - 1
    annual = (1 + total) ** (TRADING_DAYS / len(r)) - 1
    vol = r.std() * np.sqrt(TRADING_DAYS)
    downside = r[r < risk_free / TRADING_DAYS]
    sortino = ((annual - risk_free) / (downside.std() * np.sqrt(TRADING_DAYS))
               if len(downside) else np.nan)
    wealth = (1 + r).cumprod()
    beta = r.cov(b) / b.var()
    benchmark_annual = (1 + b).prod() ** (TRADING_DAYS / len(b)) - 1
    alpha = annual - (risk_free + beta * (benchmark_annual - risk_free))
    out = {
        "Annual_Return": annual,
        "Annual_Vol": vol,
        "Sharpe": (annual - risk_free) / vol,
        "Sortino": sortino,
        "Max_Drawdown": (wealth / wealth.cummax() - 1).min(),
        "Alpha": alpha,
        "Beta": beta,
        "Total_Return": total,
    }
    return {k: round(float(v), 4) for k, v in out.items()}


def sharpe_standard_error(sharpe, n_days):
    """Standard error of an annualised Sharpe ratio for iid returns (Lo, 2002)."""
    daily = sharpe / np.sqrt(TRADING_DAYS)
    return float(np.sqrt((1 + daily ** 2 / 2) / n_days) * np.sqrt(TRADING_DAYS))
