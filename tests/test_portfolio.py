import numpy as np
import pandas as pd
import pytest

from src.portfolio import (
    calculate_metrics, markowitz_max_sharpe, portfolio_returns, sharpe_standard_error)

DATES = pd.bdate_range("2023-01-02", periods=500)


@pytest.fixture
def prices():
    rng = np.random.default_rng(0)
    returns = rng.normal(0.0004, 0.01, (len(DATES), 8))
    return pd.DataFrame(100 * np.cumprod(1 + returns, axis=0), DATES, list("ABCDEFGH"))


def test_weights_respect_budget_and_bounds(prices):
    weights, *_ = markowitz_max_sharpe(list(prices), prices)
    w = np.array(list(weights.values()))
    assert w.sum() == pytest.approx(1)
    assert w.min() >= 0.02 - 1e-9 and w.max() <= 0.20 + 1e-9


def test_beats_equal_weight_in_sample(prices):
    *_, sharpe = markowitz_max_sharpe(list(prices), prices)
    r = prices.pct_change().dropna()
    w = np.full(8, 1 / 8)
    equal = (w @ r.mean() * 252 - 0.04) / np.sqrt(w @ (r.cov() * 252) @ w)
    assert sharpe >= equal - 1e-9


def test_matches_closed_form_without_binding_bounds(prices):
    names = ["A", "B", "C"]
    mu = {"A": 0.10, "B": 0.12, "C": 0.11}
    weights, *_ = markowitz_max_sharpe(names, prices, mu_override=mu, bounds=(0, 1))
    sigma = prices[names].pct_change().dropna().cov() * 252
    raw = np.linalg.solve(sigma, np.array([mu[n] - 0.04 for n in names]))
    assert (raw > 0).all()
    np.testing.assert_allclose(list(weights.values()), raw / raw.sum(), atol=1e-3)


def test_mu_override_shifts_weights(prices):
    mu = dict.fromkeys(prices, 0.05) | {"A": 0.50}
    weights, *_ = markowitz_max_sharpe(list(prices), prices, mu_override=mu)
    assert weights["A"] == pytest.approx(0.20, abs=1e-6)


def test_calibration_window_ignores_later_prices(prices):
    changed = prices.copy()
    changed.iloc[300:] *= 3
    end = DATES[299]
    a, *_ = markowitz_max_sharpe(list(prices), prices, end=end)
    b, *_ = markowitz_max_sharpe(list(prices), changed, end=end)
    assert a == b


def test_infeasible_bounds_raise(prices):
    with pytest.raises(ValueError):
        markowitz_max_sharpe(["A", "B"], prices)


def test_portfolio_returns_missing_values_and_tickers():
    r = pd.DataFrame({"A": [0.01, np.nan], "B": [0.03, 0.02]})
    out = portfolio_returns(r, {"A": 0.25, "B": 0.25, "GONE": 0.5})
    np.testing.assert_allclose(out, [0.02, 0.01])


def test_benchmark_against_itself():
    r = pd.Series(np.random.default_rng(1).normal(0.0005, 0.01, 301))
    m = calculate_metrics(r, r)
    assert m["Beta"] == 1.0
    assert m["Alpha"] == 0.0


def test_metrics_on_known_path():
    r = pd.Series([0.10, -0.50, 0.20])
    m = calculate_metrics(r, pd.Series([0.01, -0.01, 0.02]))
    assert m["Total_Return"] == pytest.approx(1.1 * 0.5 * 1.2 - 1, abs=1e-4)
    assert m["Max_Drawdown"] == pytest.approx(-0.5)


def test_sharpe_standard_error_of_published_horizon():
    assert sharpe_standard_error(2.2713, 301) == pytest.approx(0.92, abs=0.01)
