"""Hugging Face dataset ``tejhq/indian-markets``: NSE prices and delivery data.

End-of-day data for every NSE equity built from the official NSE bhavcopy
(https://huggingface.co/datasets/tejhq/indian-markets). Used trees:

* ``prices_adjusted/nse_YYYY.parquet``  raw OHLCV + ``adj_close`` (back-adjusted
  for splits, bonuses and dividends) for every NSE equity, 2010 onward
* ``delivery/nse/year=YYYY/nse_YYYY.parquet``  delivery quantity and delivery %
* ``symbol_history/nse.parquet``  which symbol an ISIN traded under, and when

Licence: free for personal and research use; the data derives from NSE/BSE
public files, so check exchange terms before redistributing it.

Incremental sync: the HF API lists every file with its content hash (LFS sha256).
A local manifest stores the hashes already downloaded; only new or changed
files are fetched. In practice that is the current-year files (rewritten every
trading day) plus any older year whose adjustment factors changed.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import requests

from . import config as C

HF_CACHE = C.CACHE_DIR / "hf"
MANIFEST = HF_CACHE / "manifest.json"


def _tree(path: str) -> list[dict]:
    r = requests.get(f"{C.HF_API}/tree/main/{path}", params={"recursive": "true"}, timeout=60)
    r.raise_for_status()
    return [f for f in r.json() if f.get("type") == "file"]


def _wanted_files() -> list[dict]:
    """Remote files needed by the project, with their content hash."""
    files = []
    for prefix in ("prices_adjusted", "delivery/nse", "symbol_history"):
        for f in _tree(prefix):
            p = f["path"]
            if prefix == "prices_adjusted" and not Path(p).name.startswith("nse_"):
                continue  # BSE files are not used
            if prefix == "symbol_history" and not p.endswith("nse.parquet"):
                continue
            year = "".join(ch for ch in Path(p).stem if ch.isdigit())
            if year and int(year) < C.HF_FIRST_YEAR:
                continue
            files.append({"path": p, "hash": (f.get("lfs") or {}).get("oid") or f.get("oid"),
                          "size": f.get("size", 0)})
    return files


def sync() -> dict:
    """Download new/changed dataset files. Returns {'downloaded': [...], 'unchanged': n}."""
    HF_CACHE.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    downloaded, unchanged = [], 0
    for f in _wanted_files():
        local = HF_CACHE / f["path"]
        if manifest.get(f["path"]) == f["hash"] and local.exists():
            unchanged += 1
            continue
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_suffix(".part")
        with requests.get(f"{C.HF_FILES}/{f['path']}", stream=True, timeout=300) as r:
            r.raise_for_status()
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
        tmp.replace(local)
        manifest[f["path"]] = f["hash"]
        MANIFEST.write_text(json.dumps(manifest, indent=1))  # save progress after every file
        downloaded.append(f"{f['path']} ({f['size'] / 1e6:.1f} MB)")
    print(f"[hf] {len(downloaded)} file(s) downloaded, {unchanged} unchanged")
    for d in downloaded:
        print("   +", d)
    return {"downloaded": downloaded, "unchanged": unchanged}


def _local(pattern: str) -> list[Path]:
    return sorted(HF_CACHE.glob(pattern))


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def stock_prices(symbols: list[str]) -> pd.DataFrame:
    """Daily prices for the given *current* NSE symbols, following renames.

    Each current symbol is mapped to every ISIN it has traded under (face-value
    splits issue a new ISIN), and every row with one of those ISINs is taken,
    including rows from before a rename (e.g. ZOMATO -> ETERNAL).
    Returns Date, Ticker (current symbol), raw_symbol (symbol on that day),
    Open, High, Low, Close, Adj Close, Volume.
    """
    hist = pd.read_parquet(HF_CACHE / "symbol_history" / "nse.parquet")
    isin_to_current = {}
    for sym in symbols:
        for isin in hist.loc[hist.symbol == sym, "isin"].dropna().unique():
            isin_to_current[isin] = sym
    cols = ["date", "symbol", "series", "isin", "open", "high", "low", "close", "volume", "adj_close"]
    frames = []
    for f in _local("prices_adjusted/nse_*.parquet"):
        df = pd.read_parquet(f, columns=cols)
        by_isin = df["isin"].isin(isin_to_current.keys())
        by_symbol = df.symbol.isin(symbols) & df["isin"].isna()  # pre-2012 rows have no ISIN
        frames.append(df[by_isin | by_symbol])
    df = pd.concat(frames, ignore_index=True)
    df["Ticker"] = df["isin"].map(isin_to_current).fillna(df.symbol)
    # prefer the normal EQ series when a stock also printed in BE/BZ (trade-for-trade) that day
    df["_eq"] = (df.series == "EQ").astype(int)
    df = df.sort_values(["Ticker", "date", "_eq"]).drop_duplicates(["Ticker", "date"], keep="last")
    df = df.rename(columns={"date": "Date", "symbol": "raw_symbol", "open": "Open", "high": "High",
                            "low": "Low", "close": "Close", "volume": "Volume", "adj_close": "Adj Close"})
    df["Date"] = pd.to_datetime(df["Date"])
    df = df[df.Date >= pd.Timestamp(C.PRICE_START)]
    return df[["Date", "Ticker", "raw_symbol", "Open", "High", "Low", "Close", "Adj Close", "Volume"]].reset_index(
        drop=True)


def delivery() -> pd.DataFrame:
    """NSE delivery position for every EQ stock: Date, symbol, traded_qty, deliv_qty, deliv_pct."""
    frames = []
    for f in _local("delivery/nse/year=*/nse_*.parquet"):
        d = pd.read_parquet(f, columns=["date", "symbol", "series", "volume", "delivery_qty", "delivery_pct"])
        frames.append(d[d.series == "EQ"])
    d = pd.concat(frames, ignore_index=True).rename(columns={
        "date": "Date", "volume": "traded_qty", "delivery_qty": "deliv_qty", "delivery_pct": "deliv_pct"})
    d["Date"] = pd.to_datetime(d["Date"])
    d = d[d.Date >= pd.Timestamp(C.NSE_DATA_START)]
    return d[["Date", "symbol", "traded_qty", "deliv_qty", "deliv_pct"]].reset_index(drop=True)
