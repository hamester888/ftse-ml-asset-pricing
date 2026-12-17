"""
step02b_macro.py — monthly macro series, shifted to the month they
were actually PUBLIC.

Problem in the dissertation: Macro.xlsx stamps each value on its
reference period. Example: UK GDP for Q2 2020 (-21.9%, the COVID crash)
appears in June 2020, but ONS first published it on 12 August 2020.
A model trained on June 2020 data would "know" the size of the crash
two months early. That is look-ahead bias.

Fix: shift each series forward by its publication lag (MACRO_LAGS in
config.py). After the shift, the value in row m is the latest figure
an investor could actually have seen at the end of month m.

Remaining limitation (state it in the paper): these are today's REVISED
figures, not the first-release ("real-time") figures investors saw.

Run:     python src/step02b_macro.py
Output:  data/processed/macro_monthly.csv
"""
import pandas as pd

from config import MACRO_FILE, MACRO_MONTHLY_FILE, MACRO_COLS, MACRO_LAGS


def load_macro():
    m = pd.read_excel(MACRO_FILE)
    m.columns = m.columns.str.strip()
    # one cell says 29/02/2025, a date that does not exist (2025 is not a
    # leap year). errors="coerce" turns it into NaT so we can repair it.
    bad = pd.to_datetime(m["Date"], errors="coerce").isna()
    if bad.any():
        print(f"  unreadable dates fixed: {m.loc[bad, 'Date'].tolist()}")
        m.loc[bad, "Date"] = "2025-02-28"
    m["month"] = pd.to_datetime(m["Date"]).dt.to_period("M")
    return m.set_index("month")[MACRO_COLS].sort_index()


def apply_publication_lags(m):
    """Shift each column down by its lag: value for month m appears in m + lag."""
    out = pd.DataFrame(index=m.index)
    for col in MACRO_COLS:
        out[col] = m[col].shift(MACRO_LAGS[col])
    return out


def main():
    print(f"Reading {MACRO_FILE.name} ...")
    raw = load_macro()
    lagged = apply_publication_lags(raw)

    # show the COVID example so the effect is visible
    window = pd.period_range("2020-05", "2020-09", freq="M")
    print("\nGDP growth, as stamped in the file vs. as publicly known:")
    print(pd.DataFrame({"file (reference period)": raw.loc[window, "GDP"],
                        "public at month-end": lagged.loc[window, "GDP"]}).to_string())

    lagged.to_csv(MACRO_MONTHLY_FILE)
    print(f"\n{len(lagged)} months, {lagged.index.min()} to {lagged.index.max()}")
    print(f"Saved -> {MACRO_MONTHLY_FILE}")


if __name__ == "__main__":
    main()
