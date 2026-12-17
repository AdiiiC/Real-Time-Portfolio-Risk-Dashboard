import math

import pytest

from risk.greeks import black_scholes_greeks


def test_call_greeks_match_textbook_values():
    # Hull's at-the-money example: S = K = 100, T = 1y, r = 5%, sigma = 20%.
    g = black_scholes_greeks(S=100, K=100, T=1.0, r=0.05, sigma=0.20, option_type="call")
    assert g == {"delta": 0.6368, "gamma": 0.018762, "theta": -0.0176,
                 "vega": 0.3752, "rho": 0.5323}


def test_put_call_greek_relationships_with_dividends():
    args = dict(S=120, K=110, T=0.5, r=0.04, sigma=0.3, q=0.02)
    call = black_scholes_greeks(option_type="call", **args)
    put = black_scholes_greeks(option_type="put", **args)
    assert call["delta"] - put["delta"] == pytest.approx(math.exp(-0.02 * 0.5), abs=2e-4)
    assert call["gamma"] == put["gamma"]
    assert call["vega"] == put["vega"]


@pytest.mark.parametrize("bad", [dict(T=0), dict(sigma=0), dict(S=0), dict(K=-1)])
def test_invalid_inputs_return_no_greeks(bad):
    args = dict(S=100, K=100, T=1.0, r=0.05, sigma=0.2) | bad
    assert black_scholes_greeks(**args) == {}
