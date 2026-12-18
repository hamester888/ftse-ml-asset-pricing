"""
check_yahoo.py — before trusting Yahoo, compare it with Bloomberg.

Three checks for every stock:
  1. Do Yahoo's price returns (Close) match Bloomberg's PX_LAST returns?
     If the correlation is low, the ticker mapping is probably wrong.
  2. Are there 100x jumps? Yahoo sometimes mixes pence and pounds for
     London stocks, which shows up as a +/-460% log-return spike.
  3. How much do dividends add? Total return (Adj Close) minus price
     return, per year. Should be roughly 0-6% for most stocks.

Run:   python src/check_yahoo.py
"""
import numpy as np
import pandas as pd

from config import CLEAN_PANEL_FILE, YAHOO_PRICES_FILE


def monthly_log_returns(df, price_col):
    df = df.sort_values(["Ticker", "month"])
    return np.log(df[price_col] / df.groupby("Ticker")[price_col].shift(1))


def main():
    bb = pd.read_csv(CLEAN_PANEL_FILE, usecols=["Ticker", "month", "ret"])
    yh = pd.read_csv(YAHOO_PRICES_FILE)
    yh["ret_price"] = monthly_log_returns(yh, "close")
    yh["ret_total"] = monthly_log_returns(yh, "adj_close")

    m = bb.merge(yh, on=["Ticker", "month"], how="inner").dropna()
    print(f"Matched stock-months: {len(m):,} of {bb['ret'].notna().sum():,} Bloomberg returns\n")

    stats = m.groupby("Ticker").apply(lambda g: pd.Series({
        "months": len(g),
        "corr_price": g["ret"].corr(g["ret_price"]),
        "max_abs_yahoo_ret": g["ret_total"].abs().max(),
        "dividend_pa_%": 1200 * (g["ret_total"] - g["ret_price"]).mean(),
    }), include_groups=False).round(3)

    bad_map = stats[stats["corr_price"] < 0.9]
    jumps = stats[stats["max_abs_yahoo_ret"] > 1.0]
    print(f"Stocks with corr(Bloomberg, Yahoo price returns) < 0.9: {len(bad_map)}")
    print(bad_map.to_string() if len(bad_map) else "  none")
    print(f"\nStocks with a monthly Yahoo return above 100% in absolute value: {len(jumps)}")
    print(jumps.to_string() if len(jumps) else "  none")

    print("\nDividend contribution (total minus price return), % per year:")
    print(stats["dividend_pa_%"].describe().round(2).to_string())

    mro = m[(m["Ticker"] == "MRO LN Equity") & (m["month"].isin(["2015-12", "2016-01", "2016-02"]))]
    print("\nMelrose around January 2016 (Bloomberg vs Yahoo):")
    print(mro[["month", "ret", "ret_price", "ret_total"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
