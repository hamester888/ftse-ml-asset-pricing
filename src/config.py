"""
config.py — one place for every path and setting in the project.

Every other script does `from config import ...`, so if a folder or a
setting changes, we change it here once instead of in ten files.
"""
from pathlib import Path

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
# __file__ is this file (src/config.py). .parent is src/, .parent again
# is the project root. This works on any computer, wherever the folder is.
ROOT = Path(__file__).resolve().parent.parent

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

# Raw inputs
BLOOMBERG_FILE = DATA_RAW / "cleaned_ftse100_data.csv"   # all 91 firms, missing values kept
OLD_PANEL_FILE = DATA_RAW / "Data with macro.csv"        # dissertation file: only used for Total Asset
MACRO_FILE = DATA_RAW / "Macro.xlsx"
YAHOO_PRICES_FILE = DATA_RAW / "yahoo_prices.csv"           # step 00 download

# Processed outputs (one per step)
CLEAN_PANEL_FILE = DATA_PROCESSED / "panel_clean.csv"      # step 01
FEATURE_PANEL_FILE = DATA_PROCESSED / "panel_features.csv" # step 02
MACRO_MONTHLY_FILE = DATA_PROCESSED / "macro_monthly.csv"  # step 02b
MODEL_PANEL_FILE = DATA_PROCESSED / "panel_model.csv"      # step 03

# ---------------------------------------------------------------------
# Universe
# ---------------------------------------------------------------------
# Investment trusts are funds, not operating companies: their "book value"
# is a portfolio of other shares. Standard practice is to exclude them.
EXCLUDE_TICKERS = ["PSH LN Equity", "SMT LN Equity"]

# Banks and insurers: kept in the main sample, but listed so we can run a
# robustness check without them (they have no EBITDA/interest, FCF yield).
FINANCIALS = ["ADM LN Equity", "AV  LN Equity", "BARC LN Equity", "BEZ LN Equity",
              "HSBA LN Equity", "HSX LN Equity", "LGEN LN Equity", "LLOY LN Equity",
              "MNG LN Equity", "NWG LN Equity", "PHNX LN Equity", "PRU LN Equity",
              "STAN LN Equity"]

# Months where Bloomberg's PX_LAST shows a FAKE return: the company paid a
# large capital return together with a share consolidation, so the price
# per share jumps but shareholders lost nothing. Found by comparing with
# Yahoo Finance (check_yahoo.py, differences above ~20%) and confirmed with
# each company's announcements. The return for these months is set to
# missing in step 01.
# Smaller IHG special dividends (2004-12, 2006-06, 2007-06) are left in:
# they are in the training period only and removing them changes OLS-3's
# out-of-sample R2 by less than 0.01 percentage points.
CORPORATE_ACTION_MONTHS = [
    ("IHG LN Equity", "2005-06"),    # ~GBP 1bn return of capital, capital reorganisation (June 2005)
    ("MRO LN Equity", "2007-08"),    # 82.3p per share return of capital + consolidation (Aug 2007)
    ("UU  LN Equity", "2008-07"),    # 170p B share + 17-for-22 consolidation (July 2008)
    ("MRO LN Equity", "2016-01"),    # 240p B share + 7-for-48 consolidation (Jan 2016)
    ("AV  LN Equity", "2022-05"),    # 101.69p B share + 76-for-100 consolidation (May 2022)
]

# ---------------------------------------------------------------------
# Column groups (names exactly as Bloomberg exported them)
# ---------------------------------------------------------------------
PRICE_COL = "PX_LAST"

# Market-based: known on the day they are recorded
MARKET_COLS = ["PX_VOLUME", "BETA_ADJ_OVERRIDABLE", "VOLATILITY_30D", "VOLATILITY_90D"]

# Accounting: published with a delay, lagged in step 02
ACCOUNTING_COLS = [
    "PX_TO_BOOK_RATIO", "BOOK_VAL_PER_SH", "EBITDA_TO_TOT_INT_EXP", "IS_EPS",
    "PE_RATIO", "REVENUE_PER_SH", "TOT_DEBT_TO_TOT_EQY", "FREE_CASH_FLOW_YIELD",
    "RETURN_ON_ASSET", "Total Asset",
]

MACRO_COLS = ["CPI", "GILT", "VIX", "EURGBP", "GDP", "UNEMP", "TRADE BALANCE", "CCI"]

# ---------------------------------------------------------------------
# Lags (in months) = when each number was actually public
# ---------------------------------------------------------------------
ACCOUNTING_LAG_MONTHS = 4   # UK firms publish results ~2-4 months after period end

# Macro: the Excel file stamps each value on its REFERENCE period (e.g. Q2 GDP
# in June), but ONS publishes it weeks later. Lag = months until it was public.
MACRO_LAGS = {
    "CPI": 1,             # month m CPI released mid-month m+1
    "GILT": 0,            # market price, known immediately
    "VIX": 0,             # market price
    "EURGBP": 0,          # market price
    "GDP": 2,             # quarter ending in m: first estimate ~6 weeks later
    "UNEMP": 2,           # 3 months to m: published ~6 weeks later
    "TRADE BALANCE": 2,   # month m: published ~6 weeks later
    "CCI": 0,             # GfK confidence: published at the end of the same month
}

# ---------------------------------------------------------------------
# Features (built in step 02) and target
# ---------------------------------------------------------------------
FEATURE_COLS = [
    "bm", "ep", "cfp", "sp",                  # valuation
    "roa", "int_cov", "lev",                  # profitability, coverage, leverage
    "log_assets", "asset_growth",             # size, investment
    "beta", "vol_30d", "vol_90d", "log_volume",  # risk and trading
    "rev_1m", "mom_6m", "mom_12m",            # past returns
]
TARGET_COL = "fut_ret"

# ---------------------------------------------------------------------
# Sample and out-of-sample design
# ---------------------------------------------------------------------
MIN_STOCKS_PER_MONTH = 30
FIRST_TEST_YEAR = 2013      # first year we forecast "for real"
VALIDATION_YEARS = 3        # tuning window just before each test year
RANDOM_SEED = 42

# ---------------------------------------------------------------------
# Results (Lesson 4)
# ---------------------------------------------------------------------
PREDICTIONS_FILE = RESULTS / "predictions.csv"
PREDICTIONS_NN_FILE = RESULTS / "predictions_nn.csv"
HYPERPARAMS_FILE = RESULTS / "hyperparams.csv"
HYPERPARAMS_NN_FILE = RESULTS / "hyperparams_nn.csv"
PREDICTIONS_NN_SEEDS_FILE = RESULTS / "predictions_nn_seeds.csv"   # step 06: every seed run
# GKX's 3-characteristic OLS benchmark: size, value, momentum
OLS3_FEATURES = ["log_assets", "bm", "mom_12m"]

