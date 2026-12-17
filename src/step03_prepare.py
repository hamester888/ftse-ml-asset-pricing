"""
step03_prepare.py — make the features ready for the models.

Two things happen here:

1. Cross-sectional rank normalisation (Gu, Kelly & Xiu 2020).
   Each month, every feature is replaced by the stock's RANK among all
   stocks that month, rescaled to the interval [-1, 1]:
       lowest stock -> -1, median stock -> 0, highest stock -> +1
   Why?
     - Outliers stop mattering: vol_30d = 1,336 is simply "the highest".
     - Features become comparable (all on the same scale).
     - It only uses data from the same month, so there is no look-ahead.
       (The dissertation's log(x - min(x) + 1) used each firm's minimum
       over the FULL sample, i.e. future data.)
   Missing values are set to 0 = the median stock, as in GKX.

2. Sample start: we drop early months with fewer than
   MIN_STOCKS_PER_MONTH stocks (ranking 5 stocks is not a cross-section).

3. Macro variables (from step 02b, already publication-lagged) are
   attached by month. They are NOT ranked: every stock has the same value
   in a given month. The models will use them in Lesson 4.

Run:     python src/step03_prepare.py
Input:   data/processed/panel_features.csv  (from step 02)
Output:  data/processed/panel_model.csv
"""
import pandas as pd

from config import (FEATURE_PANEL_FILE, MODEL_PANEL_FILE, MACRO_MONTHLY_FILE,
                    FEATURE_COLS, MACRO_COLS, TARGET_COL, MIN_STOCKS_PER_MONTH)


def rank_to_unit_interval(x):
    """
    Map one month's values of one feature to [-1, 1] by rank.
    rank(pct=True) gives values in (0, 1]; we re-centre so that the
    lowest value is exactly -1 and the highest exactly +1.
    """
    r = x.rank(method="average")          # 1 = lowest ... n = highest (NaN stays NaN)
    n = r.count()                         # number of non-missing values
    if n <= 1:
        return r * 0.0                    # nothing to compare -> 0
    return 2 * (r - 1) / (n - 1) - 1


def main():
    print(f"Reading {FEATURE_PANEL_FILE.name} ...")
    df = pd.read_csv(FEATURE_PANEL_FILE, parse_dates=["Dates"])
    df["month"] = pd.PeriodIndex(df["month"], freq="M")

    # we can only learn from rows where the target (next-month return) exists
    df = df.dropna(subset=[TARGET_COL])

    # --- sample start: enough stocks in the cross-section ---
    n_per_month = df.groupby("month")["Ticker"].transform("count")
    df = df[n_per_month >= MIN_STOCKS_PER_MONTH].copy()
    print(f"  sample: {df['month'].min()} to {df['month'].max()}, "
          f"{len(df):,} rows, {df['Ticker'].nunique()} stocks")

    # --- rank-normalise each feature within each month ---
    for col in FEATURE_COLS:
        df[col] = df.groupby("month")[col].transform(rank_to_unit_interval)
    df[FEATURE_COLS] = df[FEATURE_COLS].fillna(0.0)   # missing -> median stock

    # sanity check: every feature now lies in [-1, 1]
    lo, hi = df[FEATURE_COLS].min().min(), df[FEATURE_COLS].max().max()
    print(f"  all features now between {lo:.2f} and {hi:.2f}")

    # --- attach macro data (same value for every stock in a month, NOT ranked) ---
    macro = pd.read_csv(MACRO_MONTHLY_FILE)
    macro["month"] = pd.PeriodIndex(macro["month"], freq="M")
    df = df.merge(macro, on="month", how="left")
    n = len(df)
    df = df.dropna(subset=MACRO_COLS)
    print(f"  macro attached; rows dropped for missing macro: {n - len(df):,}")
    print(f"  final sample: {df['month'].min()} to {df['month'].max()}, "
          f"{len(df):,} rows, {df['Ticker'].nunique()} stocks")

    df.to_csv(MODEL_PANEL_FILE, index=False)
    print(f"Saved -> {MODEL_PANEL_FILE}")


if __name__ == "__main__":
    main()
