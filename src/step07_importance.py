"""
step07_importance.py — which characteristics drive the forecasts, and in
which direction?

For four models (OLS3, ENet, GBRT, NN3) we rebuild, for every test year,
exactly the model that made the forecasts (same hyperparameters, from
results/hyperparams*.csv), and then ask two questions on the TEST data:

1. IMPORTANCE (Gu, Kelly & Xiu 2020): how much does out-of-sample R² fall
   if we hide one characteristic? "Hiding" = setting it to 0, which after
   ranking means "every stock looks like the median stock".
       importance_j = R²(all features) - R²(feature j set to 0)
   Shares are the positive drops scaled to sum to 100%.

2. DIRECTION: holding everything else as it is, how does the forecast change
   when a stock moves from the 25th to the 75th percentile of feature j
   (rank -0.5 -> +0.5)? Positive = higher values predict higher returns.
   Reported in % per month.

Both are computed on test years only, so they describe what the models
actually used out of sample.

Run:     python src/step07_importance.py      (about 3 minutes)
Output:  results/table_importance.csv, results/fig_importance.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                     # draw to a file, no window
import matplotlib.pyplot as plt

from config import (FEATURE_COLS, TARGET_COL, OLS3_FEATURES, RESULTS,
                    HYPERPARAMS_FILE, HYPERPARAMS_NN_FILE, RANDOM_SEED)
from splits import yearly_splits
from step04_models import MODELS
from step04b_neural_nets import (ARCHITECTURES, N_SEEDS, load_panel,
                                 train_with_early_stopping)
from sklearn.linear_model import LinearRegression

MODELS_TO_EXPLAIN = ["OLS3", "ENet_chars", "GBRT_chars", "NN3"]


# ---------------------------------------------------------------------
# Rebuild the fitted model for one test year
# ---------------------------------------------------------------------
def fitted_predictor(name, X, y, tr, va, year, hp, hp_nn):
    """
    Return a function f(X_test) -> forecasts, identical to the model that
    produced the out-of-sample forecasts in step 04 / 04b.
    """
    if name == "OLS3":
        cols = [FEATURE_COLS.index(c) for c in OLS3_FEATURES]
        m = LinearRegression().fit(X[tr | va][:, cols], y[tr | va])
        return lambda Xt: m.predict(Xt[:, cols])

    if name == "NN3":
        p = hp_nn[(hp_nn["test_year"] == year) & (hp_nn["model"] == name)].iloc[0]
        scale = y[tr].std()
        nets = [train_with_early_stopping(ARCHITECTURES[name], p["alpha"], p["lr"],
                                          RANDOM_SEED + s, X[tr], y[tr] / scale,
                                          X[va], y[va] / scale)[0]
                for s in range(N_SEEDS)]
        return lambda Xt: np.mean([n.predict(Xt) for n in nets], axis=0) * scale

    # ENet_chars, GBRT_chars: settings chosen in step 04 for this year
    base = name.replace("_chars", "")
    build, grid = MODELS[base]
    row = hp[(hp["test_year"] == year) & (hp["model"] == name)].iloc[0]
    params = {k: row[k] for k in grid}
    params = {k: int(v) if float(v).is_integer() and k in ("depth", "n", "k") else v
              for k, v in params.items()}
    m = build(**params).fit(X[tr | va], y[tr | va])
    return lambda Xt: np.ravel(m.predict(Xt))


# ---------------------------------------------------------------------
# Importance and direction
# ---------------------------------------------------------------------
def explain(name, df, hp, hp_nn):
    X = df[FEATURE_COLS].to_numpy()
    y = df[TARGET_COL].to_numpy()
    k = len(FEATURE_COLS)

    sse_full, sse_without, sum_sq = 0.0, np.zeros(k), 0.0
    effect_sum, n_test = np.zeros(k), 0
    for year, tr, va, te in yearly_splits(df["month"]):
        tr, va, te = tr.to_numpy(), va.to_numpy(), te.to_numpy()
        f = fitted_predictor(name, X, y, tr, va, year, hp, hp_nn)
        Xt, yt = X[te], y[te]

        sse_full += np.sum((yt - f(Xt)) ** 2)
        sum_sq += np.sum(yt ** 2)
        for j in range(k):
            Xh = Xt.copy(); Xh[:, j] = 0.0                        # hide feature j
            sse_without[j] += np.sum((yt - f(Xh)) ** 2)
            Xlo = Xt.copy(); Xlo[:, j] = -0.5                     # 25th percentile
            Xhi = Xt.copy(); Xhi[:, j] = 0.5                      # 75th percentile
            effect_sum[j] += np.sum(f(Xhi) - f(Xlo))
        n_test += len(yt)

    r2_full = 1 - sse_full / sum_sq
    r2_without = 1 - sse_without / sum_sq
    drop = 100 * (r2_full - r2_without)                           # in % points
    pos = np.clip(drop, 0, None)
    share = 100 * pos / pos.sum() if pos.sum() > 0 else np.zeros(k)
    print(f"  {name}: R²oos = {100 * r2_full:.3f}%")
    return pd.DataFrame({"model": name, "feature": FEATURE_COLS,
                         "R2_drop_pp": drop, "share_%": share,
                         "effect_%_per_month": 100 * effect_sum / n_test})


# ---------------------------------------------------------------------
# Figure: one panel per model, features in the same order everywhere
# ---------------------------------------------------------------------
def plot(table, path):
    order = (table.groupby("feature")["share_%"].mean()
             .sort_values().index.tolist())              # most important at the top
    fig, axes = plt.subplots(1, len(MODELS_TO_EXPLAIN), figsize=(13, 5.5), sharey=True)
    for ax, name in zip(axes, MODELS_TO_EXPLAIN):
        t = table[table["model"] == name].set_index("feature").loc[order]
        ax.barh(order, t["share_%"], color="#257de0", height=0.6)
        # sign of the effect next to each bar: + higher value -> higher return
        for i, (s, e) in enumerate(zip(t["share_%"], t["effect_%_per_month"])):
            if s > 0:
                ax.text(s + 1, i, "+" if e > 0 else "\u2212", va="center",
                        fontsize=9, color="#191919")
        ax.set_title(name.replace("_chars", ""), fontsize=11, color="#191919")
        ax.set_xlim(0, max(10, t["share_%"].max() * 1.25))
        ax.set_xlabel("share of importance (%)", fontsize=9, color="#666666")
        ax.tick_params(colors="#666666", labelsize=9)
        ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#cccccc")
    fig.suptitle("Variable importance, out of sample 2013-2025 "
                 "(+/\u2212: higher value predicts higher/lower return)",
                 fontsize=11, color="#191919")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    df = load_panel()
    hp = pd.read_csv(HYPERPARAMS_FILE)
    hp_nn = pd.read_csv(HYPERPARAMS_NN_FILE)

    table = pd.concat([explain(m, df, hp, hp_nn) for m in MODELS_TO_EXPLAIN])
    table.to_csv(RESULTS / "table_importance.csv", index=False)

    wide = table.pivot(index="feature", columns="model", values="share_%")[MODELS_TO_EXPLAIN]
    wide = wide.loc[wide.mean(axis=1).sort_values(ascending=False).index]
    print("\n=== Share of importance (%) ===")
    print(wide.round(1).to_string())
    eff = table.pivot(index="feature", columns="model",
                      values="effect_%_per_month")[MODELS_TO_EXPLAIN].loc[wide.index]
    print("\n=== Direction: forecast change from 25th to 75th percentile (% per month) ===")
    print(eff.round(3).to_string())

    plot(table, RESULTS / "fig_importance.png")
    print(f"\nSaved -> table_importance.csv and fig_importance.png in {RESULTS}")


if __name__ == "__main__":
    main()
