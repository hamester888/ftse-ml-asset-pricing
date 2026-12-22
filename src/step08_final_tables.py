"""
step08_final_tables.py — the tables and figure that go into the paper.

Nothing new is estimated here: this script only combines and scores the
forecasts made in steps 04, 04b and 06.

Neural networks: step 06 showed that a single run depends on its random
seed. For the paper we therefore average each network's forecasts across
all 5 base-seed runs (5 runs x 5 networks = 25 networks per architecture),
as Gu, Kelly & Xiu (2020) do with their ensembles. The spread across
runs is reported separately (results/table_nn_seeds.csv).

Outputs (in results/):
  table1_r2.csv          R²oos and Diebold-Mariano t vs OLS3, chars and chars x macro
  table2_portfolios.csv  long, short and long-short quintile portfolios
  table3_robustness.csv  R²oos and long-short return by subperiod and without financials
  table4_post2020.csv    2020-2025 with and without the two largest crash months
  fig_cumulative.png     cumulative long-short return, OLS3 vs best ML models

Robustness:
  - Subperiods 2013-2019 and 2020-2025 (before / from COVID).
  - Without financials: the same forecasts, scored only on non-financial
    stocks (banks and insurers are dropped from the test set and from the
    portfolio sorts). The models themselves are not re-estimated.

Run:     python src/step08_final_tables.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (PREDICTIONS_FILE, PREDICTIONS_NN_SEEDS_FILE, RESULTS,
                    TARGET_COL, FINANCIALS)
from step05_evaluate import N_GROUPS, newey_west_t, r2_zero

BASE = ["OLS", "Huber", "ENet", "PCR", "PLS", "RF", "GBRT"]
NETS = ["NN1", "NN2", "NN3"]
ORDER = ["OLS3"] + BASE + NETS                       # row order in the tables
ROBUST_MODELS = ["OLS3", "ENet", "RF", "GBRT", "NN1", "NN3"]
PLOT_MODELS = {"OLS3": "#257de0", "GBRT": "#f47230", "NN1": "#00b894"}


# ---------------------------------------------------------------------
# Data: one column per model (characteristics version), plus macro versions
# ---------------------------------------------------------------------
def load_forecasts():
    p = pd.read_csv(PREDICTIONS_FILE)
    seeds = pd.read_csv(PREDICTIONS_NN_SEEDS_FILE)
    for net in NETS:
        cols = [c for c in seeds.columns if c.startswith(f"{net}_s")]
        seeds[net] = seeds[cols].mean(axis=1)        # 25-network average
    p = p.merge(seeds[["Ticker", "month"] + NETS], on=["Ticker", "month"])
    # short names: "ENet_chars" -> "ENet"; macro versions keep "_macro"
    return p.rename(columns={f"{b}_chars": b for b in BASE})


# ---------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------
def dm_t(df, model, bench="OLS3"):
    d = ((df[TARGET_COL] - df[bench]) ** 2 - (df[TARGET_COL] - df[model]) ** 2)
    return newey_west_t(d.groupby(df["month"]).mean().to_numpy())


def legs(df, model):
    """Monthly simple returns of the top quintile, bottom quintile and long-short."""
    def one_month(g):
        q = pd.qcut(g[model].rank(method="first"), N_GROUPS, labels=False)
        r = np.exp(g[TARGET_COL]) - 1
        hi, lo = r[q == N_GROUPS - 1].mean(), r[q == 0].mean()
        return pd.Series({"long": hi, "short": lo, "ls": hi - lo})
    return df.groupby("month")[[model, TARGET_COL]].apply(one_month)


def max_drawdown(r):
    """Largest fall from a peak of the cumulative (summed) return, in % points."""
    cum = r.cumsum()
    return 100 * (cum - cum.cummax()).min()


# ---------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------
def table1(df):
    rows = []
    for m in ORDER:
        row = {"model": m, "R2_chars_%": 100 * r2_zero(df[TARGET_COL], df[m]),
               "DM_t_chars": np.nan if m == "OLS3" else dm_t(df, m)}
        mac = f"{m}_macro"
        if mac in df:
            row.update({"R2_macro_%": 100 * r2_zero(df[TARGET_COL], df[mac]),
                        "DM_t_macro": dm_t(df, mac)})
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def table2(df):
    rows = []
    for m in ORDER:
        L = legs(df, m)
        rows.append({"model": m,
                     "long_%": 100 * L["long"].mean(),
                     "short_%": 100 * L["short"].mean(),
                     "LS_%": 100 * L["ls"].mean(),
                     "LS_sd_%": 100 * L["ls"].std(),
                     "Sharpe": L["ls"].mean() / L["ls"].std() * np.sqrt(12),
                     "t_stat": newey_west_t(L["ls"].to_numpy()),
                     "max_drawdown_pp": max_drawdown(L["ls"])})
    return pd.DataFrame(rows).set_index("model")


def table3(df):
    year = pd.PeriodIndex(df["month"], freq="M").year
    samples = {"full 2013-2025": df,
               "2013-2019": df[year <= 2019],
               "2020-2025": df[year >= 2020],
               "without financials": df[~df["Ticker"].isin(FINANCIALS)]}
    out = {}
    for label, d in samples.items():
        for m in ROBUST_MODELS:
            ls = legs(d, m)["ls"]
            out[(label, "R2_%")] = out.get((label, "R2_%"), {}) | \
                {m: 100 * r2_zero(d[TARGET_COL], d[m])}
            out[(label, "LS_%")] = out.get((label, "LS_%"), {}) | {m: 100 * ls.mean()}
            out[(label, "t")] = out.get((label, "t"), {}) | {m: newey_west_t(ls.to_numpy())}
    t = pd.DataFrame(out)
    t.columns = pd.MultiIndex.from_tuples(t.columns)
    return t


def table4(df):
    """
    Is the post-2020 breakdown only the two crash months? Returns are dated by
    the month they are EARNED (formation month + 1). We score 2020-2025 with
    and without November 2020 (vaccine news) and January 2022.
    """
    earned = pd.PeriodIndex(df["month"], freq="M") + 1
    crash = earned.isin([pd.Period("2020-11", "M"), pd.Period("2022-01", "M")])
    post = earned >= pd.Period("2020-01", "M")
    rows = []
    for label, mask in [("2020-2025", post), ("2020-2025 excl. Nov 2020, Jan 2022", post & ~crash)]:
        d = df[mask]
        for m in ROBUST_MODELS:
            ls = legs(d, m)["ls"]
            rows.append({"sample": label, "model": m,
                         "R2_%": 100 * r2_zero(d[TARGET_COL], d[m]),
                         "LS_%": 100 * ls.mean(), "t": newey_west_t(ls.to_numpy()),
                         "months": len(ls)})
    return pd.DataFrame(rows).set_index(["sample", "model"])


# ---------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------
def figure(df, path):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ends = []
    for m, colour in PLOT_MODELS.items():
        L = legs(df, m)["ls"]
        cum = 100 * L.cumsum()
        # portfolios formed at the end of month t earn month t+1: plot at t+1
        x = (pd.PeriodIndex(cum.index, freq="M") + 1).to_timestamp()
        ax.plot(x, cum.values, color=colour, linewidth=2, label=m)
        ends.append((x[-1], cum.values[-1], m, colour))
    # direct labels at the line ends, pushed apart if they would overlap
    ends.sort(key=lambda e: e[1])
    lo, hi = ax.get_ylim()
    gap = 0.05 * (hi - lo)                           # minimum vertical spacing
    placed = []
    for x_end, y_end, m, colour in ends:
        y_lab = max(y_end, placed[-1] + gap) if placed else y_end
        placed.append(y_lab)
        ax.annotate(f"{m}  {y_end:.0f}%", (x_end, y_end), xytext=(x_end, y_lab),
                    textcoords="data", va="center", fontsize=9, color="#191919")
    for t in ax.texts:                               # small shift right of the line end
        t.set_x(t.get_position()[0] + pd.Timedelta(days=45))
    ax.axhline(0, color="#c2c2c2", linewidth=1)
    ax.set_ylabel("cumulative long-short return (%, sum of monthly returns)",
                  fontsize=9, color="#666666")
    ax.set_title("Long-short quintile portfolios, out of sample 2013-2025",
                 fontsize=11, color="#191919", loc="left")
    ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#666666", labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor="#666666")
    ax.margins(x=0.02)
    fig.tight_layout()
    fig.subplots_adjust(right=0.86)                  # room for end labels
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    df = load_forecasts()
    print(f"Test period: {df['month'].min()} to {df['month'].max()}, "
          f"{df['month'].nunique()} months, {len(df):,} stock-months\n")

    t1, t2, t3, t4 = table1(df), table2(df), table3(df), table4(df)
    for name, t, title in [("table1_r2.csv", t1, "Table 1: out-of-sample R² (%) and DM t vs OLS3"),
                           ("table2_portfolios.csv", t2, "Table 2: quintile portfolios (% per month)"),
                           ("table3_robustness.csv", t3, "Table 3: robustness"),
                           ("table4_post2020.csv", t4, "Table 4: 2020-2025 with and without crash months")]:
        print(f"=== {title} ===")
        print(t.round(3).to_string(), "\n")
        t.round(4).to_csv(RESULTS / name)

    figure(df, RESULTS / "fig_cumulative.png")
    print(f"Saved -> table1_r2.csv ... table4_post2020.csv, "
          f"fig_cumulative.png in {RESULTS}")


if __name__ == "__main__":
    main()
