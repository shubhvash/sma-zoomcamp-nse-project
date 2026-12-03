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
PRICE_START = "2014-01-01"      # prices from 2014 so 252-day indicators are warm by mid-2015
NSE_DATA_START = "2015-01-01"   # NSE FII archive (and delivery) used from here
MODEL_START = "2015-06-01"      # first modelling date (after the warm-up)
TRAIN_END = "2022-12-31"        # train:  MODEL_START .. TRAIN_END
VALID_END = "2024-12-31"        # valid:  TRAIN_END .. VALID_END (tuning / rules)
                                # test:   VALID_END .. today (never used for choices)

# ---------------------------------------------------------------------------
# Universe: NIFTY 100 constituents (NIFTY 50 + NIFTY Next 50), downloaded
# from niftyindices.com. Stock prices + delivery come from the Hugging Face
# dataset tejhq/indian-markets (official NSE bhavcopy, back-adjusted).
# ---------------------------------------------------------------------------
UNIVERSE_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty100list.csv"

# Hugging Face dataset (public, no key): https://huggingface.co/datasets/tejhq/indian-markets
# Data licence: free for personal and research use (derived from NSE/BSE public files).
HF_DATASET = "tejhq/indian-markets"
HF_API = f"https://huggingface.co/api/datasets/{HF_DATASET}"
HF_FILES = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main"
HF_FIRST_YEAR = 2014

# NSE indices from Yahoo Finance (the HF dataset covers equities only): ticker -> feature name
NSE_INDEXES = {
    "^NSEI": "nifty50",
    "^NSEBANK": "niftybank",
    "^INDIAVIX": "indiavix",
    "^NSMIDCP": "niftynext50",
    "^CNX100": "nifty100",
    "^CRSLDX": "nifty500",
    "^CNXIT": "niftyit",
    "^CNXPHARMA": "niftypharma",
    "^CNXAUTO": "niftyauto",
    "^CNXMETAL": "niftymetal",
    "^CNXFMCG": "niftyfmcg",
    "^CNXREALTY": "niftyrealty",
    "^CNXPSUBANK": "niftypsubank",
    "NIFTY_FIN_SERVICE.NS": "niftyfinsvc",
    "^CNXENERGY": "niftyenergy",
    "^CNXINFRA": "niftyinfra",
    "^CNXCONSUM": "niftyconsumption",
    "^CNXPSE": "niftypse",
    "^CNXMNC": "niftymnc",
}

# Global series from Yahoo Finance (lecture data source).
# They close after NSE, so features lag them by one day.
YAHOO_GLOBAL = {
    "^GSPC": "sp500",
    "^VIX": "vix",
    "INR=X": "usdinr",
    "BZ=F": "brent",
    "GC=F": "gold",
}
GLOBAL_LAGGED = {"sp500", "vix", "brent", "gold"}

# FRED series (lecture data source). Downloaded as CSV, no API key needed.
FRED_SERIES = {
    "DGS10": "us_10y_yield",
    "DGS2": "us_2y_yield",
    "DFF": "fed_funds",
    "INDIRLTLT01STM": "india_10y_yield",     # monthly
}

# niftyindices "Industry" -> sector index used for sector-relative features
SECTOR_INDEX = {
    "Information Technology": "niftyit",
    "Healthcare": "niftypharma",
    "Automobile and Auto Components": "niftyauto",
    "Metals & Mining": "niftymetal",
    "Fast Moving Consumer Goods": "niftyfmcg",
    "Realty": "niftyrealty",
    "Financial Services": "niftyfinsvc",
    "Oil Gas & Consumable Fuels": "niftyenergy",
    "Power": "niftyenergy",
    "Capital Goods": "niftyinfra",
    "Construction": "niftyinfra",
    "Construction Materials": "niftyinfra",
    "Telecommunication": "niftyinfra",
    "Consumer Services": "niftyconsumption",
    "Consumer Durables": "niftyconsumption",
}
DEFAULT_SECTOR_INDEX = "nifty500"

# ---------------------------------------------------------------------------
# Prediction target and trading constants.
# ---------------------------------------------------------------------------
HORIZON_DAYS = 5                 # predict 5-trading-day (one week) forward return
TARGET_COL = "is_positive_growth_5d_future"
TARGET_RETURN_COL = "growth_future_5d"

INITIAL_CAPITAL = 1_000_000      # INR
MAX_POSITIONS = 10               # concurrent positions (universe: 100 stocks)
MAX_NEW_PER_DAY = 4
MIN_VALID_TRADES = 50            # a strategy needs >= 50 valid-period trades to be selectable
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
