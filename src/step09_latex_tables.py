"""
step09_latex_tables.py — write the paper's tables as LaTeX files, straight
from the result files, and copy the figures next to the paper.

Why: in the dissertation, numbers were typed into tables by hand and some
came from different runs. Here every number in the paper is produced by
the code. If a result changes, re-run this script and recompile the paper.

Run:     python src/step09_latex_tables.py
Output:  paper/tables/*.tex   (used in main.tex with \\input{tables/...})
         paper/figures/*.png
"""
import shutil

import numpy as np
import pandas as pd

from config import ROOT, RESULTS, FEATURE_PANEL_FILE, FEATURE_COLS, TARGET_COL

PAPER = ROOT / "paper"
TABLES = PAPER / "tables"
FIGURES = PAPER / "figures"

# how each variable is named in the paper
LABELS = {
    "bm": "Book-to-market", "ep": "Earnings yield", "cfp": "Cash-flow yield",
    "sp": "Sales-to-price", "roa": "Return on assets", "int_cov": "Interest coverage",
    "lev": "Debt-to-equity", "log_assets": "Log total assets",
    "asset_growth": "Asset growth", "beta": "Beta", "vol_30d": "Volatility (30d)",
    "vol_90d": "Volatility (90d)", "log_volume": "Log trading volume",
    "rev_1m": "1-month return (reversal)", "mom_6m": "Momentum (6m)",
    "mom_12m": "Momentum (12m)", TARGET_COL: "Next-month log return",
}
MODEL_LABELS = {"OLS3": "OLS-3 (size, value, momentum)", "OLS": "OLS", "Huber": "Huber",
                "ENet": "Elastic net", "PCR": "PCR", "PLS": "PLS", "RF": "Random forest",
                "GBRT": "GBRT", "NN1": "NN1", "NN2": "NN2", "NN3": "NN3"}


def num(x, d=2):
    """Format a number for LaTeX; missing values become an en dash."""
    if pd.isna(x):
        return "--"
    s = f"{x:.{d}f}"
    return f"${s}$" if s.startswith("-") else s


def write(name, lines):
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  wrote tables/{name}")


# ---------------------------------------------------------------------
def table_descriptive():
    df = pd.read_csv(FEATURE_PANEL_FILE)
    df = df[(df["month"] >= "2000-03") & (df["month"] <= "2025-02")]
    rows = []
    for c in [TARGET_COL] + FEATURE_COLS:
        x = df[c]
        rows.append([LABELS[c], num(x.mean(), 3), num(x.std(), 3), num(x.quantile(.01), 3),
                     num(x.median(), 3), num(x.quantile(.99), 3), num(100 * x.isna().mean(), 1)])
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Variable & Mean & Std.\ dev. & 1st pct. & Median & 99th pct. & Missing (\%) \\",
             r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("descriptive.tex", lines)


def table_r2():
    t = pd.read_csv(RESULTS / "table1_r2.csv", index_col=0)
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r" & \multicolumn{2}{c}{Characteristics} & \multicolumn{2}{c}{+ Macro interactions} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"Model & $R^2_{oos}$ (\%) & DM $t$ & $R^2_{oos}$ (\%) & DM $t$ \\", r"\midrule"]
    for m, r in t.iterrows():
        lines.append(f"{MODEL_LABELS[m]} & {num(r['R2_chars_%'])} & {num(r['DM_t_chars'])} & "
                     f"{num(r['R2_macro_%'])} & {num(r['DM_t_macro'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("r2.tex", lines)


def table_portfolios():
    t = pd.read_csv(RESULTS / "table2_portfolios.csv", index_col=0)
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r"Model & Long & Short & Long--short & Std.\ dev. & Sharpe & $t$ & Max.\ drawdown \\",
             r"\midrule"]
    for m, r in t.iterrows():
        lines.append(f"{MODEL_LABELS[m]} & {num(r['long_%'])} & {num(r['short_%'])} & "
                     f"{num(r['LS_%'])} & {num(r['LS_sd_%'])} & {num(r['Sharpe'])} & "
                     f"{num(r['t_stat'])} & {num(r['max_drawdown_pp'], 1)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("portfolios.tex", lines)


def table_robustness():
    t = pd.read_csv(RESULTS / "table3_robustness.csv", header=[0, 1], index_col=0)
    samples = list(dict.fromkeys(t.columns.get_level_values(0)))
    head = " & ".join(rf"\multicolumn{{3}}{{c}}{{{s.replace('-', '--')}}}" for s in samples)
    rules = "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(samples)))
    lines = [r"\begin{tabular}{l" + "rrr" * len(samples) + "}", r"\toprule",
             rf" & {head} \\", rules,
             "Model" + r" & $R^2_{oos}$ & L--S & $t$" * len(samples) + r" \\", r"\midrule"]
    for m, r in t.iterrows():
        cells = []
        for s in samples:
            cells += [num(r[(s, "R2_%")]), num(r[(s, "LS_%")]), num(r[(s, "t")])]
        lines.append(f"{MODEL_LABELS[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("robustness.tex", lines)


def table_post2020():
    t = pd.read_csv(RESULTS / "table4_post2020.csv")
    samples = list(dict.fromkeys(t["sample"]))
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r" & \multicolumn{3}{c}{All months} & \multicolumn{3}{c}{Excl.\ Nov 2020, Jan 2022} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Model & $R^2_{oos}$ & L--S & $t$ & $R^2_{oos}$ & L--S & $t$ \\", r"\midrule"]
    a = t[t["sample"] == samples[0]].set_index("model")
    b = t[t["sample"] == samples[1]].set_index("model")
    for m in a.index:
        lines.append(f"{MODEL_LABELS[m]} & {num(a.loc[m, 'R2_%'])} & {num(a.loc[m, 'LS_%'])} & "
                     f"{num(a.loc[m, 't'])} & {num(b.loc[m, 'R2_%'])} & {num(b.loc[m, 'LS_%'])} & "
                     f"{num(b.loc[m, 't'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("post2020.tex", lines)


def table_nn_seeds():
    t = pd.read_csv(RESULTS / "table_nn_seeds.csv")
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Model & Base seed & $R^2_{oos}$ (\%) & Long--short (\%) & Sharpe & $t$ \\",
             r"\midrule"]
    for m, g in t.groupby("model"):
        for _, r in g.iterrows():
            lines.append(f"{m} & {int(r['base_seed'])} & {num(r['R2oos_%'])} & "
                         f"{num(r['LS_mean_%'])} & {num(r['Sharpe'])} & {num(r['t_stat'])} \\\\")
        lines.append(f"{m} & mean & {num(g['R2oos_%'].mean())} & {num(g['LS_mean_%'].mean())} & "
                     f"{num(g['Sharpe'].mean())} & {num(g['t_stat'].mean())} \\\\")
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    write("nn_seeds.tex", lines)


def copy_figures():
    FIGURES.mkdir(parents=True, exist_ok=True)
    for f in ["fig_importance.png", "fig_cumulative.png"]:
        shutil.copy(RESULTS / f, FIGURES / f)
        print(f"  copied figures/{f}")


def main():
    print("Writing LaTeX tables ...")
    table_descriptive()
    table_r2()
    table_portfolios()
    table_robustness()
    table_post2020()
    table_nn_seeds()
    copy_figures()


if __name__ == "__main__":
    main()
