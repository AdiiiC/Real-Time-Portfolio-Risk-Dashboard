import numpy as np
import pandas as pd
import pytest

from risk.backtesting import (
    basel_traffic_light,
    christoffersen_independence_test,
    kupiec_test,
    run_historical_backtest,
)


def _series(values):
    return pd.Series(values, index=pd.date_range("2024-01-01", periods=len(values), freq="B"))


def test_kupiec_rejects_a_model_that_never_breaches():
    # 99% VaR over 250 days expects 2.5 breaches; zero is evidence of overstated risk.
    result = kupiec_test(_series([1.0] * 250), _series([0.0] * 250), confidence=0.99)
    assert result["n_breach"] == 0
    assert result["lr_statistic"] == pytest.approx(5.0252, abs=1e-4)
    assert result["p_value"] == pytest.approx(0.0250, abs=1e-4)
    assert not result["passed"]


def test_kupiec_passes_when_breach_rate_matches_expectation():
    pnl = [-2.0 if i % 20 == 0 else 0.0 for i in range(200)]  # exactly 5% breaches
    result = kupiec_test(_series([1.0] * 200), _series(pnl), confidence=0.95)
    assert result["n_breach"] == 10
    assert result["lr_statistic"] == pytest.approx(0.0, abs=1e-12)
    assert result["passed"]


@pytest.mark.parametrize("breaches, zone", [(4, "green"), (5, "yellow"), (9, "yellow"), (10, "red")])
def test_basel_zones_for_99pct_var_over_250_days(breaches, zone):
    assert basel_traffic_light(breaches, 250, confidence=0.99) == zone


def test_christoffersen_flags_clustered_breaches():
    clustered = np.zeros(250, dtype=bool)
    clustered[100:112] = True
    assert not christoffersen_independence_test(pd.Series(clustered))["independent"]

    rng = np.random.default_rng(0)
    scattered = rng.uniform(size=250) < 0.05
    assert christoffersen_independence_test(pd.Series(scattered))["independent"]


def test_backtest_compares_each_days_var_with_that_days_pnl():
    rng = np.random.default_rng(1)
    dates = pd.date_range("2023-01-02", periods=300, freq="B")
    returns_df = pd.DataFrame(rng.normal(0, 0.01, (300, 2)), index=dates, columns=["AAPL", "MSFT"])
    prices = {"AAPL": 100.0, "MSFT": 50.0}  # PORTFOLIO holds 100 AAPL and 80 MSFT
    nav = 100.0 * 100 + 50.0 * 80
    lookback = 250

    result = run_historical_backtest(returns_df, prices, confidence=0.95, lookback=lookback)

    port = returns_df.values @ np.array([100.0 * 100, 50.0 * 80]) / nav
    assert result["n_total"] == len(returns_df) - lookback
    assert result["var_series"].index[0] == dates[lookback]
    assert result["var_series"].iloc[0] == pytest.approx(-np.percentile(port[:lookback], 5) * nav)
    assert result["pnl_series"].iloc[0] == pytest.approx(port[lookback] * nav)
    assert result["pnl_series"].index[-1] == dates[-1]
