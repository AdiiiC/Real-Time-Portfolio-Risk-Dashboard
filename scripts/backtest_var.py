"""Reproducible VaR backtest on real market data.

Runs the dashboard's rolling historical-simulation VaR backtest (Kupiec,
Christoffersen, Basel traffic light) on the default PORTFOLIO over a fixed date
range, so the results in the README can be regenerated:

    python -m scripts.backtest_var --start 2019-01-01 --end 2026-12-01
"""
import argparse

import yfinance as yf

from config.settings import PORTFOLIO
from risk.backtesting import run_multi_confidence_backtest


def main():
    ap = argparse.ArgumentParser(description="Rolling historical-simulation VaR backtest.")
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default="2026-12-01", help="exclusive end date")
    ap.add_argument("--lookback", type=int, default=250, help="estimation window in trading days")
    args = ap.parse_args()

    tickers = sorted(PORTFOLIO)
    close = yf.download(tickers, start=args.start, end=args.end,
                        auto_adjust=True, progress=False)["Close"][tickers].dropna()
    returns = close.pct_change().dropna()
    # Constant positions from settings.PORTFOLIO, valued at the last close.
    prices = close.iloc[-1].to_dict()

    print(f"{len(tickers)} tickers, {returns.index[0].date()} to {returns.index[-1].date()}, "
          f"{len(returns)} daily returns, {args.lookback}-day rolling window\n")
    print("| VaR level | Days tested | Breaches | Breach rate | Expected | Kupiec p | "
          "Christoffersen p | Basel zone |")
    print("|---|---|---|---|---|---|---|---|")
    results = run_multi_confidence_backtest(returns, prices, confidences=(0.95, 0.99),
                                            lookback=args.lookback)
    for conf, r in results.items():
        print(f"| {conf:.0%} | {r['n_total']:,} | {r['n_breach']} | {r['breach_rate']}% | "
              f"{r['expected_rate']}% | {r['p_value']} | {r['christoffersen']['p_ind']} | "
              f"{r['traffic_light']} |")


if __name__ == "__main__":
    main()
