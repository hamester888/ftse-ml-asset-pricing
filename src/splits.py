"""
splits.py — the out-of-sample design. This is the most important fix
compared with the dissertation.

The dissertation used ONE 80/20 split, and tuned hyperparameters with
TimeSeriesSplit on data sorted by Ticker. That split the data by COMPANY,
not by TIME, so validation months were also in the training data (leakage).

Here we follow Gu, Kelly & Xiu (2020): an expanding window, refitted
every year, with three blocks that never overlap and always run in
time order:

   |------------- train -------------|-- validation --|-- test --|
   start                              3 years           1 year

For test year 2013: train = start..2009, validate = 2010-2012, test = 2013
For test year 2014: train = start..2010, validate = 2011-2013, test = 2014
...and so on until the last year of data.

  - train:      fit the model
  - validation: choose hyperparameters (e.g. penalty, tree depth)
  - test:       forecast. Never touched before this point.

Stitching all test years together gives one long out-of-sample record.

Run on its own to print the schedule:  python src/splits.py
"""
import pandas as pd

from config import MODEL_PANEL_FILE, FIRST_TEST_YEAR, VALIDATION_YEARS


def yearly_splits(months):
    """
    Yield (test_year, train_mask, valid_mask, test_mask) for each test year.
    `months` is a pandas Series of monthly Periods (one per row of data).
    Masks are True/False Series selecting the rows for each block.
    """
    years = months.dt.year
    for test_year in range(FIRST_TEST_YEAR, years.max() + 1):
        valid_start = test_year - VALIDATION_YEARS
        train_mask = years < valid_start
        valid_mask = (years >= valid_start) & (years < test_year)
        test_mask = years == test_year
        yield test_year, train_mask, valid_mask, test_mask


def main():
    df = pd.read_csv(MODEL_PANEL_FILE)
    months = pd.PeriodIndex(df["month"], freq="M").to_series(index=df.index)

    print(f"{'test':>6} | {'train':>17} | {'validation':>17} | rows (train/valid/test)")
    for yr, tr, va, te in yearly_splits(months):
        print(f"{yr:>6} | {str(months[tr].min())} - {str(months[tr].max())} | "
              f"{str(months[va].min())} - {str(months[va].max())} | "
              f"{tr.sum():,} / {va.sum():,} / {te.sum():,}")


if __name__ == "__main__":
    main()
