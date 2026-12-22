# Machine Learning and the Cross-Section of FTSE 100 Returns

Do machine learning methods predict UK large-cap stock returns better than a simple linear
model? This repository contains the full, reproducible code for a study of 89 FTSE 100
firms from 2000 to 2025. It follows the design of Gu, Kelly and Xiu (2020, *Review of
Financial Studies*) and compares eleven models, from OLS to neural networks, on an
expanding window with a 2013–2025 out-of-sample period.

The project is a corrected and extended version of my MSc dissertation in Investment
Management (Henley Business School, University of Reading, 2025).

## Main findings

| Model | Out-of-sample R² (% per month) | Long–short return (% per month) | t-stat |
|---|---:|---:|---:|
| OLS-3 (size, value, momentum) | 0.27 | 0.56 | 1.37 |
| Elastic net | 0.15 | 0.30 | 0.75 |
| Random forest | 0.23 | 0.46 | 1.07 |
| Gradient-boosted trees | 0.31 | 0.46 | 1.19 |
| Neural network, 1 layer | 0.33 | 0.47 | 1.26 |
| Neural network, 3 layers | 0.30 | 0.75 | 1.96 |

*Test period January 2013 – February 2025 (146 months). Long–short: equal-weighted top minus
bottom quintile. Neural-network forecasts average 25 networks (5 runs × 5 random starts).*

1. **No model significantly beats the three-characteristic OLS benchmark** (largest
   Diebold–Mariano t-statistic: 0.37). In US data, machine learning roughly doubles the
   benchmark's R²; in the FTSE 100 the gain is small and not significant.
2. **Twelve-month momentum is the main signal**, followed by short-term reversal, trading
   volume and cash-flow yield. Book-to-market adds almost nothing.
3. **Macroeconomic interactions make forecasts worse** (OLS: −10.0%), because the models
   overfit 144 inputs with fewer than 90 stocks.
4. **Predictability broke down in 2020.** From 2013 to 2019 all models predict well
   (R² about 1%, long–short returns 1.0–1.5% per month, all significant). From 2020 they lose
   money, starting with a 28% loss in November 2020, when vaccine news triggered a momentum
   crash.

![Cumulative long-short returns](results/fig_cumulative.png)

![Variable importance](results/fig_importance.png)

## Method in brief

- **No look-ahead:** accounting data lagged 4 months; macroeconomic series moved to their
  publication dates; characteristics ranked within each month to [−1, 1].
- **Out-of-sample design:** expanding window refitted every year; 3-year validation block
  for tuning; the test year is never used for fitting or model selection.
- **Models:** OLS-3, OLS, Huber, elastic net, PCR, PLS, random forest, gradient-boosted
  trees, neural networks NN1–NN3 (with early stopping and seed ensembles); each linear and
  tree model also with characteristic × macro interactions.
- **Evaluation:** R² against a zero forecast, Diebold–Mariano tests with Newey–West
  standard errors, quintile long–short portfolios, variable importance.
- **Robustness:** subperiods, excluding financials, data corrections, neural-network seeds.

## Repository structure

```
src/
  config.py                  paths, variable lists, lags and settings
  step01_clean_panel.py      one row per firm-month; duplicates and fake returns removed
  step02_build_features.py   16 characteristics with publication lags
  step02b_macro.py           macroeconomic series at their publication dates
  step03_prepare.py          ranking within each month; attach macro data
  splits.py                  expanding-window train / validation / test schedule
  step04_models.py           linear and tree models
  step04b_neural_nets.py     neural networks NN1-NN3
  step05_evaluate.py         quick evaluation of all forecasts
  step06_nn_seeds.py         neural networks across five random-seed runs
  step07_importance.py       variable importance and figure
  step08_final_tables.py     final tables and cumulative-return figure
  step09_latex_tables.py     LaTeX versions of the tables
  run_all.py                 runs steps 01-09 in order
  step00_download_prices.py  one-off: Yahoo Finance prices used to check the Bloomberg data
  check_yahoo.py             one-off: comparison of Bloomberg and Yahoo prices
results/                     figures (tables and forecasts are created when you run the code)
```

## Data

The firm data come from Bloomberg and **are not included**, because they are licensed.
To run the code you need three files in `data/raw/`:

| File | Content |
|---|---|
| `cleaned_ftse100_data.csv` | Monthly Bloomberg panel: `Ticker`, `Dates`, `PX_LAST`, `PX_VOLUME`, `BETA_ADJ_OVERRIDABLE`, `VOLATILITY_30D`, `VOLATILITY_90D`, `PX_TO_BOOK_RATIO`, `BOOK_VAL_PER_SH`, `EBITDA_TO_TOT_INT_EXP`, `IS_EPS`, `PE_RATIO`, `REVENUE_PER_SH`, `TOT_DEBT_TO_TOT_EQY`, `FREE_CASH_FLOW_YIELD`, `RETURN_ON_ASSET` |
| `Data with macro.csv` | Earlier extract, used only for the `Total Asset` field |
| `Macro.xlsx` | Monthly UK series: `Date`, `CPI`, `GILT`, `VIX`, `EURGBP`, `GDP`, `UNEMP`, `TRADE BALANCE`, `CCI` |

The sample consists of current FTSE 100 constituents, and returns are price returns
(dividends excluded). Both limitations are discussed in the paper.

## How to run

```
conda create -n ftse python=3.11 -y
conda activate ftse
pip install -r requirements.txt
python src/run_all.py
```

The full pipeline takes about 40 minutes on a laptop. All random seeds are fixed, so the
results are reproducible.

## Reference

Gu, S., Kelly, B. and Xiu, D. (2020). Empirical asset pricing via machine learning.
*Review of Financial Studies*, 33(5), 2223–2273.

## Licence

The code is released under the MIT licence (see `LICENSE`). The licence does not cover the
Bloomberg data, which are not part of this repository.

## Author

Kian Dadvar
