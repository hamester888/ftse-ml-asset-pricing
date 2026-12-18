"""
step01_clean_panel.py — turn the raw Bloomberg extract into a clean
firm-month panel: exactly ONE row per stock per month.

Version 2: now reads cleaned_ftse100_data.csv, which still contains all
91 firms and all missing values. The dissertation's dropna() had silently
removed 17 firms (every bank and insurer, because they have no
EBITDA/interest) and every loss-making month. Here, missing values stay
missing; step 03 handles them without throwing rows away.

What this script does:
  1. Keeps the columns we need and drops excluded tickers (investment trusts).
  2. Adds Total Asset from the old dissertation file (not in the new file).
  3. Removes duplicate month rows (Bloomberg's extra fiscal-date rows).
  4. Rebuilds monthly log returns from prices.
  5. Sets 5 fake corporate-action returns to missing (list in config.py).

Run:     python src/step01_clean_panel.py
Output:  data/processed/panel_clean.csv
"""
import numpy as np
import pandas as pd

from config import (BLOOMBERG_FILE, OLD_PANEL_FILE, CLEAN_PANEL_FILE, DATA_PROCESSED,
                    PRICE_COL, MARKET_COLS, ACCOUNTING_COLS, EXCLUDE_TICKERS, FINANCIALS,
                    CORPORATE_ACTION_MONTHS)


def one_row_per_month(df):
    """
    Keep a single row per (Ticker, month): the LATEST date in that month.
    In every duplicate pair the later row has the correct month-end price.
    """
    df = df.copy()
    df["month"] = df["Dates"].dt.to_period("M")
    df = df.sort_values(["Ticker", "Dates"])
    return df.drop_duplicates(subset=["Ticker", "month"], keep="last")


def load_bloomberg():
    df = pd.read_csv(BLOOMBERG_FILE, parse_dates=["Dates"])
    print(f"  raw rows: {len(df):,}, firms: {df['Ticker'].nunique()}")
    df = df[~df["Ticker"].isin(EXCLUDE_TICKERS)]
    print(f"  after excluding investment trusts: {df['Ticker'].nunique()} firms")

    n = len(df)
    df = one_row_per_month(df)
    print(f"  duplicate month rows removed: {n - len(df):,}")

    keep = ["Ticker", "Dates", "month", PRICE_COL] + MARKET_COLS + \
           [c for c in ACCOUNTING_COLS if c != "Total Asset"]
    return df[keep]


def add_total_assets(df):
    """
    Total Asset was downloaded separately for the dissertation and only
    exists in the old file (74 firms). We take it from there, matched by
    firm and month. Firms not in the old file get missing values.
    """
    old = pd.read_csv(OLD_PANEL_FILE, usecols=["Ticker", "Dates", "Total Asset"],
                      parse_dates=["Dates"])
    old = one_row_per_month(old)[["Ticker", "month", "Total Asset"]]
    df = df.merge(old, on=["Ticker", "month"], how="left")
    print(f"  Total Asset available for {df.dropna(subset=['Total Asset'])['Ticker'].nunique()} firms")
    return df


def add_returns(df):
    """Monthly log return ln(P_t / P_{t-1}), only between consecutive months."""
    df = df.sort_values(["Ticker", "month"]).copy()
    g = df.groupby("Ticker")
    df["ret"] = np.log(df[PRICE_COL] / g[PRICE_COL].shift(1))

    gap = (df["month"] - g["month"].shift(1)).apply(lambda x: x.n if pd.notna(x) else np.nan)
    df.loc[gap != 1, "ret"] = np.nan
    print(f"  rows with a gap before them (return set to missing): {(gap > 1).sum()}")

    # fake returns from capital returns + share consolidations (see config.py)
    fake = pd.MultiIndex.from_frame(df[["Ticker", "month"]].astype(str)).isin(
        CORPORATE_ACTION_MONTHS)
    print(f"  corporate-action months set to missing: {fake.sum()} "
          f"(returns were {np.round(df.loc[fake, 'ret'].values, 3).tolist()})")
    df.loc[fake, "ret"] = np.nan
    return df


def quality_report(df):
    print("\n=== Data quality report ===")
    print(f"rows: {len(df):,} | firms: {df['Ticker'].nunique()} "
          f"(of which financials: {df['Ticker'].isin(FINANCIALS).groupby(df['Ticker']).first().sum()}) | "
          f"months: {df['month'].min()} to {df['month'].max()}")

    per_month = df.groupby("month")["Ticker"].count()
    print(f"firms per month: min {per_month.min()}, median {per_month.median():.0f}, "
          f"max {per_month.max()}")

    r = df["ret"].dropna()
    print(f"monthly log return: mean {r.mean():.4f}, sd {r.std():.4f}, "
          f"min {r.min():.3f}, max {r.max():.3f}")
    print(f"share of exactly-zero returns: {(r == 0).mean():.2%}")
    print(f"loss-making firm-months (EPS < 0): {(df['IS_EPS'] < 0).sum():,}")

    print("\nmissing values per column (%):")
    print((df.isna().mean() * 100).round(1).sort_values(ascending=False).to_string())


def main():
    print(f"Reading {BLOOMBERG_FILE.name} ...")
    df = load_bloomberg()
    df = add_total_assets(df)
    df = add_returns(df)
    quality_report(df)

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PANEL_FILE, index=False)
    print(f"\nSaved -> {CLEAN_PANEL_FILE}")


if __name__ == "__main__":
    main()
