import pytest

from risk.stress_scenarios import run_sensitivity_analysis, run_stress_tests

PORTFOLIO = {"AAPL": 10, "JPM": 20}
PRICES = {"AAPL": 200.0, "JPM": 150.0}
NAV = 10 * 200.0 + 20 * 150.0


def test_market_crash_loses_twenty_percent_of_nav():
    pnl = run_stress_tests(PRICES, portfolio=PORTFOLIO)
    assert pnl["Market Crash -20%"] == pytest.approx(-0.20 * NAV)


def test_custom_scenario_ignores_tickers_not_held():
    pnl = run_stress_tests(PRICES, portfolio=PORTFOLIO,
                           custom_scenarios={"Banks -10%": {"JPM": -0.10, "GS": -0.50}})
    assert pnl["Banks -10%"] == pytest.approx(-0.10 * 20 * 150.0)


def test_sensitivity_is_linear_in_the_shock():
    pnl = run_sensitivity_analysis(PRICES, "AAPL", portfolio=PORTFOLIO)
    assert pnl[0.0] == 0
    assert pnl[30.0] == pytest.approx(0.30 * 10 * 200.0)
    assert pnl[-30.0] == pytest.approx(-0.30 * 10 * 200.0)
