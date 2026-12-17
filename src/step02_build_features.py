"""
step02_build_features.py — build the model inputs (firm characteristics)
and the target (next month's return), with NO look-ahead bias.

The golden rule: every feature in row (stock i, month t) must have been
public at the end of month t. The target is the return over month t+1.

Two problems from the dissertation are fixed here:
  1. Look-ahead in accounting data. Bloomberg stamps fundamentals on the
     fiscal period-end date, but UK firms publish them ~2-4 months later.
     So every accounting number is lagged by ACCOUNTING_LAG_MONTHS (4).
  2. Mixed currencies. Per-share fields (book value, EPS, revenue per
     share) are in each firm's REPORTING currency (USD for about a quarter of the
     firms), while prices are in pence. Comparing these levels across
     firms is meaningless. We only use unit-free ratios instead.

Run:     python src/step02_build_features.py
Input:   data/processed/panel_clean.csv   (from step 01)
Output:  data/processed/panel_features.csv
"""
import numpy as np
import pandas as pd

from config import (CLEAN_PANEL_FILE, FEATURE_PANEL_FILE, FEATURE_COLS,
                    TARGET_COL, ACCOUNTING_LAG_MONTHS, PRICE_COL)

L = ACCOUNTING_LAG_MONTHS


def check_no_gaps(df):
    """
    We lag with groupby().shift(k), which moves k ROWS back. That equals
    k MONTHS back only if every stock has one row for every month with no
    holes. Step 01 removed duplicates; here we verify there are no gaps.
    """
    step = df.groupby("Ticker")["month"].diff().dropna().apply(lambda x: x.n)
    assert (step == 1).all(), "Gaps found: row shifts would not equal month shifts!"
    print("  check passed: one row per stock per month, no gaps")


def build_features(df):
    df = df.sort_values(["Ticker", "month"]).copy()
    g = df.groupby("Ticker")

    def lag(col, k=L):
        """Value of `col` k months earlier, for the same stock."""
        return g[col].shift(k)

    # P_{t-L} / P_t : converts a ratio measured L months ago to today's price.
    # It is unit-free, so it works whatever currency the firm reports in.
    price_change = lag(PRICE_COL) / df[PRICE_COL]

    # ---------------- valuation ----------------
    # Book-to-market today = (B/P four months ago) x (P four months ago / P today)
    #                      = B_{t-4} / P_t   -> old (published) book, current price
    df["bm"] = (1 / lag("PX_TO_BOOK_RATIO")) * price_change
    df["cfp"] = (lag("FREE_CASH_FLOW_YIELD") / 100) * price_change  # cash-flow yield

    # Earnings and sales yields: (item / book) x (book / price).
    # EPS, revenue and book per share are all in the firm's reporting currency,
    # so item/book is unit-free; multiplying by bm gives item/price.
    # Unlike 1/PE, this keeps NEGATIVE earnings (loss-making firms).
    book = lag("BOOK_VAL_PER_SH").where(lag("BOOK_VAL_PER_SH") > 0)
    df["ep"] = (lag("IS_EPS") / book) * df["bm"]
    # fallback: if book is missing but P/E exists, use 1/PE (positive earnings only)
    df["ep"] = df["ep"].fillna((1 / lag("PE_RATIO")) * price_change)
    df["sp"] = (lag("REVENUE_PER_SH") / book) * df["bm"]

    # ---------------- profitability, coverage, leverage (already ratios) ----------------
    df["roa"] = lag("RETURN_ON_ASSET")
    df["int_cov"] = lag("EBITDA_TO_TOT_INT_EXP")
    df["lev"] = lag("TOT_DEBT_TO_TOT_EQY")

    # ---------------- size and investment ----------------
    # Size: we have no market cap, so log total assets is the proxy (as in the
    # dissertation). Investment: annual asset growth, the standard CMA-style measure.
    df["log_assets"] = np.log(lag("Total Asset"))
    df["asset_growth"] = lag("Total Asset") / lag("Total Asset", L + 12) - 1

    # ---------------- market-based (known at month-end t, no lag needed) ----------------
    df["beta"] = df["BETA_ADJ_OVERRIDABLE"]
    df["vol_30d"] = df["VOLATILITY_30D"]
    df["vol_90d"] = df["VOLATILITY_90D"]
    df["log_volume"] = np.log(df["PX_VOLUME"].where(df["PX_VOLUME"] > 0))

    # ---------------- past returns ----------------
    # rev_1m: this month's return (short-term reversal signal)
    # mom_6m / mom_12m: cumulative log return over the previous 6 / 12 months,
    # SKIPPING the most recent month (the standard Jegadeesh-Titman definition)
    df["rev_1m"] = df["ret"]
    prev = g["ret"].shift(1)
    df["mom_6m"] = prev.groupby(df["Ticker"]).rolling(5).sum().reset_index(level=0, drop=True)
    df["mom_12m"] = prev.groupby(df["Ticker"]).rolling(11).sum().reset_index(level=0, drop=True)

    # ---------------- target ----------------
    df[TARGET_COL] = g["ret"].shift(-1)          # next month's return

    # infinities (e.g. division by zero) become missing
    df[FEATURE_COLS] = df[FEATURE_COLS].replace([np.inf, -np.inf], np.nan)
    return df


def report(df):
    print("\n=== Feature report ===")
    print("missing values per feature (%):")
    print((df[FEATURE_COLS + [TARGET_COL]].isna().mean() * 100).round(1).to_string())

    complete = df.dropna(subset=FEATURE_COLS + [TARGET_COL])
    per_month = complete.groupby("month")["Ticker"].count()
    print(f"\ncomplete rows (all features + target): {len(complete):,} "
          f"of {len(df):,}")
    print(f"months: {complete['month'].min()} to {complete['month'].max()}; "
          f"first month with at least 30 stocks: {per_month[per_month >= 30].index.min()}")

    print("\nfeature summary (complete rows):")
    print(complete[FEATURE_COLS].describe(percentiles=[0.01, 0.5, 0.99]).T.round(3).to_string())


def main():
    print(f"Reading {CLEAN_PANEL_FILE.name} ...")
    df = pd.read_csv(CLEAN_PANEL_FILE, parse_dates=["Dates"])
    df["month"] = df["Dates"].dt.to_period("M")
    check_no_gaps(df)

    df = build_features(df)
    report(df)

    out = df[["Ticker", "month", "Dates", PRICE_COL, TARGET_COL] + FEATURE_COLS]
    out.to_csv(FEATURE_PANEL_FILE, index=False)
    print(f"\nSaved -> {FEATURE_PANEL_FILE}")


if __name__ == "__main__":
    main()
