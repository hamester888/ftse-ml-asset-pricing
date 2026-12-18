"""
step04_models.py — train every model on the expanding window and save
its out-of-sample forecasts.

For each test year (see splits.py):
  1. For each model, try every hyperparameter setting in its grid:
     fit on TRAIN, score on VALIDATION.
  2. Keep the setting with the best validation score.
  3. Refit that setting on TRAIN + VALIDATION (more data, still all
     before the test year) and forecast the TEST year.
The test year is never used for fitting or choosing anything.

Two input sets ("specs") are run for every model:
  chars : the 16 ranked characteristics
  macro : characteristics PLUS characteristic x macro interactions
          (Gu, Kelly & Xiu 2020). A macro level on its own is the same for
          every stock, so it cannot rank stocks; the interaction lets the
          effect of e.g. momentum depend on VIX or gilt yields.

Validation score = R² against a forecast of zero (the GKX measure):
    R² = 1 - sum((r - r_hat)²) / sum(r²)

Run:     python src/step04_models.py        (takes about 15 minutes)
Output:  results/predictions.csv   (forecasts)
         results/hyperparams.csv   (winning settings, per test year and model)
"""
import time
from itertools import product

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, HuberRegressor, LinearRegression
from sklearn.pipeline import make_pipeline

from config import (MODEL_PANEL_FILE, PREDICTIONS_FILE, HYPERPARAMS_FILE, RESULTS,
                    FEATURE_COLS, MACRO_COLS, TARGET_COL, OLS3_FEATURES, RANDOM_SEED)
from splits import yearly_splits


# ---------------------------------------------------------------------
# 1. Scoring
# ---------------------------------------------------------------------
def r2_zero(y, y_hat):
    """R² against a zero forecast (Gu, Kelly & Xiu 2020)."""
    return 1 - np.sum((y - y_hat) ** 2) / np.sum(y ** 2)


# ---------------------------------------------------------------------
# 2. Models and their hyperparameter grids
# ---------------------------------------------------------------------
# Each entry: name -> (function that builds a model from params, grid of params)
# An empty grid {} means "no hyperparameters to tune".
MODELS = {
    "OLS": (lambda: LinearRegression(), {}),

    "Huber": (lambda epsilon: HuberRegressor(epsilon=epsilon, alpha=1e-4, max_iter=500),
              {"epsilon": [1.1, 1.35, 2.0]}),

    "ENet": (lambda alpha, l1_ratio: ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=5000),
             {"alpha": list(np.logspace(-5, -2, 7)), "l1_ratio": [0.1, 0.5, 0.9]}),

    "PCR": (lambda k: make_pipeline(PCA(n_components=k), LinearRegression()),
            {"k": [1, 2, 3, 5, 8]}),

    "PLS": (lambda k: PLSRegression(n_components=k, scale=False),
            {"k": [1, 2, 3, 5]}),

    "RF": (lambda depth: RandomForestRegressor(
               n_estimators=200, max_depth=depth, max_features=0.33,
               min_samples_leaf=50, n_jobs=-1, random_state=RANDOM_SEED),
           {"depth": [2, 4, 6]}),

    # HistGradientBoosting is scikit-learn's LightGBM-style boosted trees
    "GBRT": (lambda depth, lr, n: HistGradientBoostingRegressor(
                 max_depth=depth, learning_rate=lr, max_iter=n,
                 min_samples_leaf=100, random_state=RANDOM_SEED),
             {"depth": [1, 2], "lr": [0.01, 0.05], "n": [100, 300]}),
}


def param_combinations(grid):
    """{'a': [1, 2], 'b': [3]} -> [{'a': 1, 'b': 3}, {'a': 2, 'b': 3}]"""
    if not grid:
        return [{}]
    keys = list(grid)
    return [dict(zip(keys, values)) for values in product(*grid.values())]


def predict(model, X):
    return np.ravel(model.predict(X))     # PLS returns a 2-D array; flatten it


# ---------------------------------------------------------------------
# 3. Inputs
# ---------------------------------------------------------------------
def macro_interactions(df, macro_mean, macro_sd):
    """
    Build characteristic x macro columns.
    Macro series are standardised with TRAINING-period mean and sd only,
    so the test year does not leak into the scaling.
    """
    z = (df[MACRO_COLS] - macro_mean) / macro_sd
    cols = {f"{c}_x_{m}": df[c].to_numpy() * z[m].to_numpy()
            for c in FEATURE_COLS for m in MACRO_COLS}
    return pd.concat([df[FEATURE_COLS], pd.DataFrame(cols, index=df.index)], axis=1)


def make_inputs(df, spec, train_mask):
    if spec == "chars":
        return df[FEATURE_COLS]
    train = df.loc[train_mask, MACRO_COLS]
    return macro_interactions(df, train.mean(), train.std())


# ---------------------------------------------------------------------
# 4. The expanding-window loop
# ---------------------------------------------------------------------
def tune_and_forecast(build, grid, X, y, tr, va, te):
    """Pick params on validation, refit on train+validation, forecast test."""
    best_score, best_params = -np.inf, None
    for params in param_combinations(grid):
        m = build(**params).fit(X[tr], y[tr])
        score = r2_zero(y[va], predict(m, X[va]))
        if score > best_score:
            best_score, best_params = score, params
    final = build(**best_params).fit(X[tr | va], y[tr | va])
    return predict(final, X[te]), best_params


def main():
    df = pd.read_csv(MODEL_PANEL_FILE)
    df["month"] = pd.PeriodIndex(df["month"], freq="M")
    months = df["month"]
    y = df[TARGET_COL].to_numpy()

    out, chosen = [], []
    for test_year, tr, va, te in yearly_splits(months):
        t0 = time.time()
        tr, va, te = tr.to_numpy(), va.to_numpy(), te.to_numpy()
        preds = df.loc[te, ["Ticker", "month", TARGET_COL]].copy()

        # benchmark: OLS on size, value, momentum only
        X3 = df[OLS3_FEATURES].to_numpy()
        preds["OLS3"] = LinearRegression().fit(X3[tr | va], y[tr | va]).predict(X3[te])

        for spec in ["chars", "macro"]:
            X = make_inputs(df, spec, tr).to_numpy()
            for name, (build, grid) in MODELS.items():
                p, best = tune_and_forecast(build, grid, X, y, tr, va, te)
                preds[f"{name}_{spec}"] = p
                # remember which hyperparameters won this year
                chosen.append({"test_year": test_year, "model": f"{name}_{spec}", **best})
        out.append(preds)
        print(f"  {test_year}: {te.sum():,} test rows, {time.time() - t0:.0f}s")

    preds = pd.concat(out)
    RESULTS.mkdir(parents=True, exist_ok=True)
    preds.to_csv(PREDICTIONS_FILE, index=False)
    print(f"Saved {len(preds):,} out-of-sample forecasts -> {PREDICTIONS_FILE}")

    pd.DataFrame(chosen).to_csv(HYPERPARAMS_FILE, index=False)
    print(f"Saved chosen hyperparameters -> {HYPERPARAMS_FILE}")


if __name__ == "__main__":
    main()
