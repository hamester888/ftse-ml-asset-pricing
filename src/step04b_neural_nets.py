"""
step04b_neural_nets.py — feed-forward neural networks (Gu, Kelly & Xiu 2020),
on the same expanding window as step 04.

Architectures (GKX's NN1-NN3):
  NN1: 16 inputs -> 32 -> output
  NN2: 16 inputs -> 32 -> 16 -> output
  NN3: 16 inputs -> 32 -> 16 -> 8 -> output
Each hidden layer uses ReLU: max(0, x). The extra layers let the network
learn interactions and non-linear effects that a linear model cannot.

Neural networks are easy to overfit with noisy monthly returns, so we use
GKX's three defences:
  1. L2 penalty ("alpha"), tuned on the validation years.
  2. EARLY STOPPING: we train one pass over the data at a time ("epoch")
     and score the validation years after each pass. When the score has not
     improved for PATIENCE epochs, we stop and keep the best version.
  3. ENSEMBLE: train with N_SEEDS different random starting points and
     average their forecasts. Different starts land in different solutions;
     averaging cancels much of the noise.

Differences from step 04:
  - Early stopping needs the validation years, so the final networks are
    trained on TRAIN only (as GKX do), not refitted on train + validation.
  - Inputs are the 16 characteristics only. With 144 macro interactions,
    every model in step 04 overfitted, so we leave that out here.

Run:     python src/step04b_neural_nets.py     (about 10 minutes)
Output:  results/predictions_nn.csv, results/hyperparams_nn.csv
"""
import copy
import time
import warnings
from itertools import product

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor

from config import (MODEL_PANEL_FILE, PREDICTIONS_NN_FILE, HYPERPARAMS_NN_FILE,
                    RESULTS, FEATURE_COLS, TARGET_COL, RANDOM_SEED)
from splits import yearly_splits

warnings.filterwarnings("ignore", category=ConvergenceWarning)

ARCHITECTURES = {"NN1": (32,), "NN2": (32, 16), "NN3": (32, 16, 8)}
GRID = {"alpha": [3.0, 10.0, 30.0, 100.0, 300.0], "lr": [0.001]}   # L2 penalty, learning rate
MAX_EPOCHS = 100
PATIENCE = 5
N_SEEDS = 5
BATCH_SIZE = 1024


def r2_zero(y, y_hat):
    return 1 - np.sum((y - y_hat) ** 2) / np.sum(y ** 2)


def train_with_early_stopping(layers, alpha, lr, seed, X_tr, y_tr, X_va, y_va):
    """
    Train epoch by epoch; keep the version with the best validation R².
    Returns (best network, best validation R², best epoch).
    """
    net = MLPRegressor(hidden_layer_sizes=layers, activation="relu", solver="adam",
                       alpha=alpha, learning_rate_init=lr, batch_size=BATCH_SIZE,
                       shuffle=True, random_state=seed)
    best_net, best_score, best_epoch, bad_epochs = None, -np.inf, 0, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        net.partial_fit(X_tr, y_tr)                 # one pass over the training data
        score = r2_zero(y_va, net.predict(X_va))
        if score > best_score:
            best_net, best_score, best_epoch, bad_epochs = copy.deepcopy(net), score, epoch, 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                break
    return best_net, best_score, best_epoch


def load_panel():
    df = pd.read_csv(MODEL_PANEL_FILE)
    df["month"] = pd.PeriodIndex(df["month"], freq="M")
    return df


def forecast_networks(df, base_seed=RANDOM_SEED, verbose=True):
    """
    Run NN1-NN3 over every test year. `base_seed` sets all the random starts:
    tuning uses base_seed, the ensemble uses base_seed, base_seed+1, ...
    Returns (forecasts DataFrame, chosen-hyperparameters DataFrame).
    Lesson 6b calls this with other base seeds to test robustness.
    """
    X = df[FEATURE_COLS].to_numpy()
    y = df[TARGET_COL].to_numpy()

    out, chosen = [], []
    for test_year, tr, va, te in yearly_splits(df["month"]):
        t0 = time.time()
        tr, va, te = tr.to_numpy(), va.to_numpy(), te.to_numpy()
        # Returns are tiny numbers (sd ~ 0.08); networks train better on a
        # target with sd ~ 1. Divide by a constant, multiply forecasts back.
        scale = y[tr].std()                         # from training data only
        y_s = y / scale
        preds = df.loc[te, ["Ticker", "month", TARGET_COL]].copy()

        for name, layers in ARCHITECTURES.items():
            # 1) choose alpha and learning rate with one seed
            best = None
            for alpha, lr in product(GRID["alpha"], GRID["lr"]):
                _, score, epoch = train_with_early_stopping(
                    layers, alpha, lr, base_seed, X[tr], y_s[tr], X[va], y_s[va])
                if best is None or score > best["val_r2"]:
                    best = {"alpha": alpha, "lr": lr, "val_r2": score, "epochs": epoch}

            # 2) ensemble: same settings, N_SEEDS random starts, average forecasts
            forecasts = []
            for s in range(N_SEEDS):
                net, _, _ = train_with_early_stopping(
                    layers, best["alpha"], best["lr"], base_seed + s,
                    X[tr], y_s[tr], X[va], y_s[va])
                forecasts.append(net.predict(X[te]) * scale)
            preds[name] = np.mean(forecasts, axis=0)
            chosen.append({"test_year": test_year, "model": name, **best})

        out.append(preds)
        if verbose:
            print(f"  {test_year}: {te.sum():,} test rows, {time.time() - t0:.0f}s")
    return pd.concat(out), pd.DataFrame(chosen)


def main():
    preds, chosen = forecast_networks(load_panel())
    RESULTS.mkdir(parents=True, exist_ok=True)
    preds.to_csv(PREDICTIONS_NN_FILE, index=False)
    chosen.to_csv(HYPERPARAMS_NN_FILE, index=False)
    print(f"Saved -> {PREDICTIONS_NN_FILE} and {HYPERPARAMS_NN_FILE.name}")


if __name__ == "__main__":
    main()
