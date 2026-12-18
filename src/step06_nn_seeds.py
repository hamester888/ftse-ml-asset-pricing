"""
step06_nn_seeds.py — is NN3 really the best model, or was it lucky?

A neural network starts from random weights. Different random starts give
different networks, and with a weak signal the results can differ a lot.
Our networks already average 5 random starts (the ensemble). Here we go one
level up: we re-run the WHOLE procedure (tuning + 5-network ensemble) with
different base seeds, and look at the spread of the results.

If NN3's R² and portfolio return stay high across seeds, the result is
robust. If they jump around, the 0.42% we found was partly luck.

Run:     python src/step06_nn_seeds.py      (about 12 minutes)
Input:   results/predictions_nn.csv (the base-seed run from step 04b)
Output:  results/table_nn_seeds.csv        (scores of every run)
         results/predictions_nn_seeds.csv  (forecasts of every run, used in step 08)
"""
import numpy as np
import pandas as pd

from config import (PREDICTIONS_NN_FILE, PREDICTIONS_NN_SEEDS_FILE, RESULTS,
                    TARGET_COL, RANDOM_SEED)
from step04b_neural_nets import ARCHITECTURES, forecast_networks, load_panel
from step05_evaluate import long_short, newey_west_t, r2_zero

# RANDOM_SEED (42) is the run we already have; these are 4 new ones.
# They are far apart so the ensembles never share random starts.
EXTRA_BASE_SEEDS = [1042, 2042, 3042, 4042]


def score(preds, model):
    ls = long_short(preds, model)
    return {"R2oos_%": 100 * r2_zero(preds[TARGET_COL], preds[model]),
            "LS_mean_%": 100 * ls.mean(),
            "Sharpe": ls.mean() / ls.std() * np.sqrt(12),
            "t_stat": newey_west_t(ls.to_numpy())}


def main():
    df = load_panel()
    runs = {RANDOM_SEED: pd.read_csv(PREDICTIONS_NN_FILE)}
    for seed in EXTRA_BASE_SEEDS:
        print(f"Base seed {seed} ...")
        preds, _ = forecast_networks(df, base_seed=seed, verbose=False)
        preds["month"] = preds["month"].astype(str)
        runs[seed] = preds

    rows = [{"base_seed": seed, "model": m, **score(p, m)}
            for seed, p in runs.items() for m in ARCHITECTURES]
    table = pd.DataFrame(rows)

    print("\n=== Each run ===")
    print(table.round(3).to_string(index=False))

    summary = table.groupby("model")[["R2oos_%", "LS_mean_%", "Sharpe", "t_stat"]] \
                   .agg(["mean", "std", "min", "max"]).round(3)
    print("\n=== Across seeds ===")
    print(summary.to_string())

    table.to_csv(RESULTS / "table_nn_seeds.csv", index=False)

    # keep every run's forecasts: one column per (model, seed), e.g. NN1_s1042.
    # step 08 averages them into the final neural-network forecasts.
    keys = ["Ticker", "month", TARGET_COL]
    wide = runs[RANDOM_SEED][keys].copy()
    for seed, p in runs.items():
        p = p.rename(columns={m: f"{m}_s{seed}" for m in ARCHITECTURES})
        wide = wide.merge(p.drop(columns=[TARGET_COL]), on=["Ticker", "month"])
    wide.to_csv(PREDICTIONS_NN_SEEDS_FILE, index=False)
    print(f"\nSaved -> {RESULTS / 'table_nn_seeds.csv'} and {PREDICTIONS_NN_SEEDS_FILE.name}")


if __name__ == "__main__":
    main()
