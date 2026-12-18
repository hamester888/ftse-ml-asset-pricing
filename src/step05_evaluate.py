"""
step05_evaluate.py — score the out-of-sample forecasts from steps 04 and 04b.

Three measures:

1. R²oos against zero (Gu, Kelly & Xiu 2020), in %:
       R² = 1 - sum((r - r_hat)²) / sum(r²)
   Positive = the model beats "predict 0% for every stock".
   For monthly stock returns, +0.2% to +0.5% is a GOOD number.

2. Diebold-Mariano test vs. the OLS3 benchmark (size, value, momentum).
   Each month, d_t = average squared error of OLS3 - average squared error
   of the model. If the model is better, d_t > 0 on average. The t-stat uses
   Newey-West standard errors (allowing for autocorrelation).
   |t| > 1.96 = significantly different at 5%.

3. Long-short portfolio (the economic test):
   each month, sort stocks into 5 groups by forecast; buy the top 20%,
   sell the bottom 20%, equal-weighted. Report the average monthly return,
   annualised Sharpe ratio and t-stat. (Log returns are converted to simple
   returns, because portfolio returns add up in simple returns.)

Run:     python src/step05_evaluate.py
Input:   results/predictions.csv (+ results/predictions_nn.csv if it exists)
Output:  results/table_r2.csv, results/table_portfolios.csv
"""
import numpy as np
import pandas as pd

from config import PREDICTIONS_FILE, PREDICTIONS_NN_FILE, RESULTS, TARGET_COL

N_GROUPS = 5        # quintiles (with ~85 stocks, deciles would hold only ~8)
NW_LAGS = 3         # Newey-West lags for the Diebold-Mariano test


def r2_zero(y, y_hat):
    return 1 - np.sum((y - y_hat) ** 2) / np.sum(y ** 2)


def newey_west_t(x, lags=NW_LAGS):
    """t-statistic of the mean of x, with Newey-West standard errors."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    e = x - x.mean()
    var = e @ e / n
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)                     # Bartlett weight
        var += 2 * w * (e[k:] @ e[:-k]) / n
    return x.mean() / np.sqrt(var / n)


def diebold_mariano(df, model, bench="OLS3"):
    err_m = (df[TARGET_COL] - df[model]) ** 2
    err_b = (df[TARGET_COL] - df[bench]) ** 2
    d = (err_b - err_m).groupby(df["month"]).mean()   # one number per month
    return newey_west_t(d.to_numpy())


def long_short(df, model):
    """Monthly return of top-quintile minus bottom-quintile (equal-weighted)."""
    def one_month(g):
        group = pd.qcut(g[model].rank(method="first"), N_GROUPS, labels=False)
        simple = np.exp(g[TARGET_COL]) - 1
        return simple[group == N_GROUPS - 1].mean() - simple[group == 0].mean()
    return df.groupby("month")[[model, TARGET_COL]].apply(one_month)


def load_predictions():
    """All forecasts side by side: one row per stock-month, one column per model."""
    df = pd.read_csv(PREDICTIONS_FILE)
    if PREDICTIONS_NN_FILE.exists():
        nn = pd.read_csv(PREDICTIONS_NN_FILE).drop(columns=[TARGET_COL])
        df = df.merge(nn, on=["Ticker", "month"], how="left")
    return df


def main():
    df = load_predictions()
    models = [c for c in df.columns if c not in ("Ticker", "month", TARGET_COL)]
    print(f"Test period: {df['month'].min()} to {df['month'].max()}, "
          f"{df['month'].nunique()} months, {len(df):,} stock-months\n")

    r2_rows, pf_rows = [], []
    for m in models:
        r2_rows.append({"model": m,
                        "R2oos_%": 100 * r2_zero(df[TARGET_COL], df[m]),
                        "DM_t_vs_OLS3": np.nan if m == "OLS3" else diebold_mariano(df, m)})
        ls = long_short(df, m)
        pf_rows.append({"model": m,
                        "LS_mean_%_per_month": 100 * ls.mean(),
                        "LS_sd_%": 100 * ls.std(),
                        "Sharpe_annual": ls.mean() / ls.std() * np.sqrt(12),
                        "t_stat": newey_west_t(ls.to_numpy())})

    r2 = pd.DataFrame(r2_rows).set_index("model").round(3)
    pf = pd.DataFrame(pf_rows).set_index("model").round(3)
    print("=== Out-of-sample R² (vs zero) ===")
    print(r2.to_string())
    print("\n=== Long-short quintile portfolios (equal-weighted) ===")
    print(pf.to_string())

    r2.to_csv(RESULTS / "table_r2.csv")
    pf.to_csv(RESULTS / "table_portfolios.csv")
    print(f"\nSaved -> {RESULTS / 'table_r2.csv'} and table_portfolios.csv")


if __name__ == "__main__":
    main()
