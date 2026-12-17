import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from risk.var_engine import compute_var_monte_carlo

PORTFOLIO = {"AAPL": 100, "MSFT": 80, "JPM": 70}
PRICES = {"AAPL": 200.0, "MSFT": 400.0, "JPM": 150.0}


@pytest.fixture(scope="module")
def returns_df():
    rng = np.random.default_rng(7)
    cov = np.array([[4.0, 1.5, 1.0], [1.5, 3.0, 0.8], [1.0, 0.8, 2.5]]) * 1e-4
    data = rng.multivariate_normal([0.0005, 0.0004, 0.0003], cov, size=2000)
    return pd.DataFrame(data, columns=list(PORTFOLIO),
                        index=pd.date_range("2018-01-01", periods=2000, freq="B"))


@pytest.fixture(scope="module")
def result(returns_df):
    return compute_var_monte_carlo(returns_df, PRICES, confidence=0.95, portfolio=PORTFOLIO)


def _weights_and_nav():
    values = np.array([PRICES[t] * PORTFOLIO[t] for t in PORTFOLIO])
    return values / values.sum(), values.sum()


def test_monte_carlo_var_matches_closed_form_normal_var(returns_df, result):
    w, nav = _weights_and_nav()
    mu = returns_df.mean().values @ w
    sigma = np.sqrt(w @ returns_df.cov().values @ w)
    expected = -(mu + norm.ppf(0.05) * sigma) * nav
    assert result["var_95"] == pytest.approx(expected, rel=0.04)


def test_cvar_is_at_least_var(result):
    assert result["cvar_95"] >= result["var_95"] > 0


def test_component_var_sums_to_parametric_var(returns_df, result):
    w, nav = _weights_and_nav()
    sigma = np.sqrt(w @ returns_df.cov().values @ w)
    assert sum(result["component_var"].values()) == pytest.approx(
        -norm.ppf(0.05) * sigma * nav, rel=0.01)


def test_historical_var_is_the_empirical_quantile(returns_df, result):
    w, nav = _weights_and_nav()
    port = returns_df.values @ w
    assert result["var_hist_sim"] == pytest.approx(-np.percentile(port, 5) * nav, abs=0.01)


def test_zero_value_portfolio_returns_empty_metrics(returns_df):
    empty = compute_var_monte_carlo(returns_df, {}, portfolio=PORTFOLIO)
    assert empty["total_nav"] == 0 and empty["var_95"] == 0
