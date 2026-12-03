"""Project-wide settings: paths, dates, universe and modelling constants.

Everything that a reviewer might want to tweak lives here, so the other
modules never hard-code paths or magic numbers.
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths. DATA_DIR can be pointed elsewhere (e.g. a mounted Google Drive folder
# in Colab) with the SMA_NSE_DATA_DIR environment variable.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("SMA_NSE_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"            # incremental source tables (parquet)
CACHE_DIR = DATA_DIR / "cache"        # one parsed parquet per NSE trading day
PROCESSED_DIR = DATA_DIR / "processed"  # combined feature table
MODELS_DIR = DATA_DIR / "models"      # trained models + metadata
OUTPUT_DIR = DATA_DIR / "outputs"     # predictions, trades, simulation results

for _d in (RAW_DIR, CACHE_DIR, PROCESSED_DIR, MODELS_DIR, OUTPUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Dates. Price history starts earlier than the NSE alternative data so that
# long-window indicators (252-day) are warmed up by 2015.
# ---------------------------------------------------------------------------
PRICE_START = "2013-01-01"
NSE_DATA_START = "2015-01-01"   # NSE delivery + FII archives are reliable from here
MODEL_START = "2015-06-01"      # first date used for modelling (after warm-up)
TRAIN_END = "2022-12-31"        # train:  MODEL_START .. TRAIN_END
VALID_END = "2024-12-31"        # valid:  TRAIN_END .. VALID_END (tuning / rules)
                                # test:   VALID_END .. today (never used for choices)

# ---------------------------------------------------------------------------
# Universe: NIFTY 50 constituents (downloaded from niftyindices.com, with
# a static fallback). Yahoo symbols are NSE symbols + ".NS".
# ---------------------------------------------------------------------------
NIFTY50_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv"

# Market-wide series from Yahoo Finance (same provider as the lectures).
INDEX_TICKERS = {
    "^NSEI": "nifty50",
    "^NSEBANK": "niftybank",
    "^INDIAVIX": "indiavix",
    "^GSPC": "sp500",
    "^VIX": "vix",
    "INR=X": "usdinr",
    "BZ=F": "brent",
    "GC=F": "gold",
}

# FRED series (lecture data source). Downloaded as CSV, no API key needed.
FRED_SERIES = {
    "DGS10": "us_10y_yield",
    "DGS2": "us_2y_yield",
    "DFF": "fed_funds",
    "INDIRLTLT01STM": "india_10y_yield",     # monthly
}

# ---------------------------------------------------------------------------
# Prediction target and trading constants.
# ---------------------------------------------------------------------------
HORIZON_DAYS = 5                 # predict 5-trading-day (one week) forward return
TARGET_COL = "is_positive_growth_5d_future"
TARGET_RETURN_COL = "growth_future_5d"

INITIAL_CAPITAL = 1_000_000      # INR
# Indian delivery trading costs: STT 0.1% each side + brokerage/exchange/GST/
# stamp duty. 0.15% per side (0.30% round trip) is a conservative estimate.
COST_PER_SIDE = 0.0015

# Polite scraping of NSE archives
NSE_ARCHIVE = "https://nsearchives.nseindia.com"
HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    ),
    "Accept": "*/*",
}
NSE_MAX_WORKERS = 4
