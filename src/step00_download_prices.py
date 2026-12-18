"""
step00_download_prices.py — download daily prices from Yahoo Finance for
every stock in our sample and keep the month-end values.

Why: Bloomberg's PX_LAST is the PRICE only. It ignores dividends (about
3-4% a year for the FTSE 100) and shows fake crashes when a company returns
cash to shareholders (e.g. Melrose, January 2016). Yahoo's "Adj Close" is
adjusted for dividends and splits, so its changes are TOTAL returns.

Version 2 — gentle on Yahoo's rate limit:
  - asks for 10 stocks per request (9 requests instead of 89)
  - waits 15 seconds between requests
  - if Yahoo says "Too Many Requests", waits 2 minutes, then retries
  - saves each stock to data/raw/yahoo_cache/ as soon as it arrives, so
    if the script stops, running it again only fetches what is missing

Run (needs internet):   python src/step00_download_prices.py
Output:                 data/raw/yahoo_prices.csv  (Ticker, month, close, adj_close)
"""
import time

import pandas as pd
import yfinance as yf

from config import CLEAN_PANEL_FILE, YAHOO_PRICES_FILE, DATA_RAW

START, END = "1999-11-01", "2025-04-01"
CACHE = DATA_RAW / "yahoo_cache"
BATCH_SIZE = 10
PAUSE_SECONDS = 15          # between batches
RATE_LIMIT_WAIT = 120       # after a "Too Many Requests" error
MAX_TRIES = 3


def bloomberg_to_yahoo(ticker):
    """
    'AAF LN Equity'  -> 'AAF.L'     (London stocks end in .L on Yahoo)
    'BT A LN Equity' -> 'BT-A.L'    (share classes use a dash)
    'AV  LN Equity'  -> 'AV.L'      (Bloomberg pads short codes with spaces)
    """
    code = ticker.replace(" LN Equity", "").strip()
    return code.replace(" ", "-") + ".L"


def cache_file(symbol):
    return CACHE / f"{symbol}.csv"


def to_month_end(daily):
    """Keep the last trading day of each month."""
    d = daily.dropna(subset=["Close"]).copy()
    if d.empty:
        return None
    if d.index.tz is not None:
        d.index = d.index.tz_localize(None)
    d["month"] = d.index.to_period("M")
    last = d.groupby("month").tail(1)
    return last[["month", "Close", "Adj Close"]].rename(
        columns={"Close": "close", "Adj Close": "adj_close"})


def download_batch(symbols):
    """One request for several symbols. Returns {symbol: daily DataFrame}."""
    for attempt in range(1, MAX_TRIES + 1):
        try:
            data = yf.download(symbols, start=START, end=END, auto_adjust=False,
                               group_by="ticker", threads=False, progress=False)
            if data is None or data.empty:
                raise RuntimeError("empty response")
            out = {}
            for s in symbols:
                if isinstance(data.columns, pd.MultiIndex):
                    if s not in data.columns.get_level_values(0):
                        continue
                    out[s] = data[s]
                else:                       # a single symbol may come back flat
                    out[s] = data
            return out
        except Exception as e:
            print(f"    attempt {attempt} failed: {e}")
            if attempt < MAX_TRIES:
                print(f"    waiting {RATE_LIMIT_WAIT}s before retrying ...")
                time.sleep(RATE_LIMIT_WAIT)
    return {}


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    tickers = sorted(pd.read_csv(CLEAN_PANEL_FILE, usecols=["Ticker"])["Ticker"].unique())
    sym_of = {t: bloomberg_to_yahoo(t) for t in tickers}

    todo = [s for s in sym_of.values() if not cache_file(s).exists()]
    print(f"{len(tickers)} stocks; {len(tickers) - len(todo)} already downloaded, "
          f"{len(todo)} to fetch")

    for i in range(0, len(todo), BATCH_SIZE):
        batch = todo[i:i + BATCH_SIZE]
        print(f"  batch {i // BATCH_SIZE + 1}: {', '.join(batch)}")
        for s, daily in download_batch(batch).items():
            m = to_month_end(daily)
            if m is not None:
                m.to_csv(cache_file(s), index=False)
        if i + BATCH_SIZE < len(todo):
            time.sleep(PAUSE_SECONDS)

    # combine everything in the cache into one file
    frames, missing = [], []
    for t, s in sym_of.items():
        if cache_file(s).exists():
            m = pd.read_csv(cache_file(s))
            m.insert(0, "Ticker", t)
            frames.append(m)
        else:
            missing.append(s)

    if not frames:
        print("\nNothing downloaded yet. Wait an hour and run the script again.")
        return
    prices = pd.concat(frames, ignore_index=True)
    prices.to_csv(YAHOO_PRICES_FILE, index=False)
    print(f"\nSaved {len(prices):,} stock-months for {prices['Ticker'].nunique()} stocks "
          f"-> {YAHOO_PRICES_FILE}")
    if missing:
        print(f"Still missing {len(missing)}: {', '.join(missing)}")
        print("Run the script again later to fetch only these.")


if __name__ == "__main__":
    main()
