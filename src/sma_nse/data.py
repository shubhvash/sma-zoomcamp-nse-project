"""Data ingestion: Yahoo Finance, FRED and two NSE archive datasets.

Every source is stored as one parquet table in ``data/raw`` and updated
incrementally: on each run we only download what is newer than the last
stored date (plus a small overlap to pick up late revisions).

Sources
-------
1. Yahoo Finance  - daily OHLCV for NIFTY 50 stocks + indexes/FX/commodities
2. FRED           - US rates and Indian CPI / 10Y yield (monthly)
3. NSE delivery   - "Security-wise delivery position" (MTO_ddmmyyyy.DAT):
                    traded qty, delivered qty and delivery % for *every*
                    NSE equity, every trading day (>4M rows since 2015)
4. NSE FII stats  - "FII derivatives statistics" (fii_stats_dd-Mon-yyyy.xls):
                    foreign institutional buy/sell/open-interest in index and
                    stock futures & options, every trading day
"""
from __future__ import annotations

import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf
from tqdm import tqdm

from . import config as C

# Columns that we keep for every price row
PRICE_COLS = ["Date", "Ticker", "Open", "High", "Low", "Close", "Adj Close", "Volume"]

# Static fallback (NIFTY 50 as of late 2026) in case niftyindices.com is down
_FALLBACK_NIFTY50 = (
    "ADANIENT ADANIPORTS APOLLOHOSP ASIANPAINT AXISBANK BAJAJ-AUTO BAJFINANCE "
    "BAJAJFINSV BEL BHARTIARTL CIPLA COALINDIA DRREDDY EICHERMOT ETERNAL GRASIM "
    "HCLTECH HDFCBANK HDFCLIFE HEROMOTOCO HINDALCO HINDUNILVR ICICIBANK INDUSINDBK "
    "INFY ITC JIOFIN JSWSTEEL KOTAKBANK LT M&M MARUTI NESTLEIND NTPC ONGC "
    "POWERGRID RELIANCE SBILIFE SBIN SHRIRAMFIN SUNPHARMA TATACONSUM TATAMOTORS "
    "TATASTEEL TCS TECHM TITAN TRENT ULTRACEMCO WIPRO"
).split()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _read(name: str) -> pd.DataFrame | None:
    path = C.RAW_DIR / f"{name}.parquet"
    return pd.read_parquet(path) if path.exists() else None


def _write(df: pd.DataFrame, name: str) -> Path:
    path = C.RAW_DIR / f"{name}.parquet"
    df.to_parquet(path, index=False)
    return path


def _http_get(url: str, retries: int = 3, timeout: int = 30, browser_headers: bool = True) -> bytes | None:
    """GET with retries. Returns None on 404 (holiday / file not published).

    NSE archives need browser-like headers; FRED stalls on them, so callers
    can switch them off.
    """
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=C.HTTP_HEADERS if browser_headers else None, timeout=timeout)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    return None


# ---------------------------------------------------------------------------
# Universe
# ---------------------------------------------------------------------------
def load_universe(refresh: bool = False) -> pd.DataFrame:
    """NIFTY 50 constituents with industry (used for sector dummies)."""
    path = C.RAW_DIR / "universe.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    try:
        raw = _http_get(C.NIFTY50_URL)
        uni = pd.read_csv(io.BytesIO(raw))
        uni = uni.rename(columns={"Company Name": "company", "Industry": "industry", "Symbol": "symbol"})
        uni = uni[["symbol", "company", "industry"]]
    except Exception as exc:  # pragma: no cover - network fallback
        print(f"[universe] niftyindices.com unavailable ({exc}); using static list")
        uni = pd.DataFrame({"symbol": _FALLBACK_NIFTY50, "company": _FALLBACK_NIFTY50, "industry": "Unknown"})
    uni["ticker"] = uni["symbol"] + ".NS"
    uni.to_parquet(path, index=False)
    return uni


# ---------------------------------------------------------------------------
# Yahoo Finance
# ---------------------------------------------------------------------------
def _download_yahoo(ticker: str, start: str) -> pd.DataFrame:
    for attempt in range(3):
        try:
            df = yf.Ticker(ticker).history(start=start, auto_adjust=False, actions=False)
            break
        except Exception:  # yfinance raises various errors on rate limits
            if attempt == 2:
                raise
            time.sleep(3 * (attempt + 1))
    if df.empty:
        return pd.DataFrame(columns=PRICE_COLS)
    df = df.reset_index()
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None).dt.normalize()
    df["Ticker"] = ticker
    # Drop today's partial bar while the NSE session is still running (closes 15:30 IST)
    now_ist = pd.Timestamp.now(tz="Asia/Kolkata")
    if now_ist.hour * 60 + now_ist.minute < 16 * 60:
        df = df[df.Date < now_ist.tz_localize(None).normalize()]
    return df[PRICE_COLS]


def update_yahoo(name: str, tickers: list[str], overlap_days: int = 10) -> pd.DataFrame:
    """Incrementally update a Yahoo price table.

    If the stored adjusted close disagrees with the fresh download on the
    overlapping days (a dividend/split was applied), that ticker's full
    history is re-downloaded so ``Adj Close`` stays consistent.
    """
    existing = _read(name)
    frames = []
    for ticker in tqdm(tickers, desc=f"yahoo:{name}"):
        old = existing[existing.Ticker == ticker] if existing is not None else pd.DataFrame()
        if old.empty:
            frames.append(_download_yahoo(ticker, C.PRICE_START))
            continue
        start = (old.Date.max() - pd.Timedelta(days=overlap_days)).strftime("%Y-%m-%d")
        new = _download_yahoo(ticker, start)
        overlap = old.merge(new, on="Date", suffixes=("_old", "_new"))
        if len(overlap):
            drift = (overlap["Adj Close_old"] / overlap["Adj Close_new"] - 1).abs().max()
            if drift > 0.005:  # corporate action -> refresh full history
                frames.append(_download_yahoo(ticker, C.PRICE_START))
                continue
        frames.append(pd.concat([old[old.Date < new.Date.min()] if len(new) else old, new]))
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(["Date", "Ticker"], keep="last").sort_values(["Ticker", "Date"])
    _write(df, name)
    return df


# ---------------------------------------------------------------------------
# FRED (CSV endpoint, no key)
# ---------------------------------------------------------------------------
def update_fred() -> pd.DataFrame:
    """FRED series are small, so they are simply re-downloaded each run.

    On a network failure the previously stored table is kept (FRED is slow
    at times and its series only change slowly).
    """
    try:
        return _download_fred()
    except Exception as exc:
        old = _read("fred")
        if old is None:
            raise
        print(f"[fred] download failed ({exc}); keeping stored table up to {old.Date.max():%Y-%m-%d}")
        return old


def _download_fred() -> pd.DataFrame:
    out = None
    for sid, col in C.FRED_SERIES.items():
        raw = _http_get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={C.PRICE_START}",
                        retries=4, timeout=90, browser_headers=False)
        s = pd.read_csv(io.BytesIO(raw))
        s.columns = ["Date", col]
        s["Date"] = pd.to_datetime(s["Date"])
        s[col] = pd.to_numeric(s[col], errors="coerce")
        out = s if out is None else out.merge(s, on="Date", how="outer")
    out = out.sort_values("Date")
    _write(out, "fred")
    return out


# ---------------------------------------------------------------------------
# NSE archives: one file per trading day, cached individually so that a
# re-run never downloads the same day twice (incremental by construction).
# ---------------------------------------------------------------------------
def _parse_delivery(raw: bytes, day: pd.Timestamp) -> pd.DataFrame:
    rows = []
    for line in raw.decode("latin-1").splitlines():
        parts = line.strip().split(",")
        # data rows: 20,<sr>,<symbol>,<series>,<traded qty>,<deliverable qty>,<% deliverable>
        if len(parts) == 7 and parts[0] == "20":
            rows.append(parts[2:])
    df = pd.DataFrame(rows, columns=["symbol", "series", "traded_qty", "deliv_qty", "deliv_pct"])
    df = df[df.series == "EQ"].drop(columns="series")
    for c in ("traded_qty", "deliv_qty", "deliv_pct"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.insert(0, "Date", day)
    return df


_FII_ROWS = {
    "INDEX FUTURES": "idx_fut",
    "INDEX OPTIONS": "idx_opt",
    "STOCK FUTURES": "stk_fut",
    "STOCK OPTIONS": "stk_opt",
}


def _parse_fii(raw: bytes, day: pd.Timestamp) -> pd.DataFrame:
    sheet = pd.read_excel(io.BytesIO(raw), header=None, engine="calamine")  # reads .xls and .xlsx
    rec = {"Date": day}
    for _, row in sheet.iterrows():
        label = str(row[0]).strip().upper()
        if label in _FII_ROWS:
            p = _FII_ROWS[label]
            vals = pd.to_numeric(row[1:7], errors="coerce").tolist()
            (rec[f"fii_{p}_buy_contracts"], rec[f"fii_{p}_buy_cr"],
             rec[f"fii_{p}_sell_contracts"], rec[f"fii_{p}_sell_cr"],
             rec[f"fii_{p}_oi_contracts"], rec[f"fii_{p}_oi_cr"]) = vals
    return pd.DataFrame([rec])


_NSE_DATASETS = {
    # name: (url builder, parser)
    "delivery": (
        lambda d: f"{C.NSE_ARCHIVE}/archives/equities/mto/MTO_{d:%d%m%Y}.DAT",
        _parse_delivery,
    ),
    "fii": (
        lambda d: f"{C.NSE_ARCHIVE}/content/fo/fii_stats_{d:%d-%b-%Y}.xls",
        _parse_fii,
    ),
}


def _fetch_nse_day(dataset: str, day: pd.Timestamp) -> Path:
    """Download + parse one day; cache as parquet (empty file = not published)."""
    cache = C.CACHE_DIR / dataset / f"{day:%Y%m%d}.parquet"
    if cache.exists():
        return cache
    url_fn, parser = _NSE_DATASETS[dataset]
    raw = _http_get(url_fn(day))
    if raw is None and day >= pd.Timestamp.today().normalize() - pd.Timedelta(days=4):
        # recent day not published yet: don't cache the miss, retry next run
        return cache
    df = parser(raw, day) if raw else pd.DataFrame({"Date": pd.Series(dtype="datetime64[ns]")})
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    time.sleep(0.2)  # be polite to NSE
    return cache


def update_nse(dataset: str, trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """Incremental update of an NSE dataset.

    The stored table (data/raw/nse_<dataset>.parquet) is the source of truth:
    only trading days that are neither in it nor already cached (e.g. as a
    known holiday/missing file) are downloaded, then appended.
    """
    existing = _read(f"nse_{dataset}")
    have = set(existing.Date.unique()) if existing is not None else set()
    days = [d for d in trading_days if d >= pd.Timestamp(C.NSE_DATA_START) and d not in have]
    todo = [d for d in days if not (C.CACHE_DIR / dataset / f"{d:%Y%m%d}.parquet").exists()]
    if todo:
        with ThreadPoolExecutor(max_workers=C.NSE_MAX_WORKERS) as pool:
            futures = {pool.submit(_fetch_nse_day, dataset, d): d for d in todo}
            for f in tqdm(as_completed(futures), total=len(todo), desc=f"nse:{dataset}"):
                try:
                    f.result()
                except Exception as exc:  # keep going; the day is retried next run
                    print(f"[nse:{dataset}] {futures[f]:%Y-%m-%d} failed: {exc}")
    new = [pd.read_parquet(p) for d in days
           if (p := C.CACHE_DIR / dataset / f"{d:%Y%m%d}.parquet").exists()]
    new = [f for f in new if len(f)]
    if not new and existing is not None:
        return existing
    df = pd.concat(([existing] if existing is not None else []) + new, ignore_index=True)
    df = df.drop_duplicates(subset=[c for c in ("Date", "symbol") if c in df.columns], keep="last")
    df = df.sort_values("Date").reset_index(drop=True)
    _write(df, f"nse_{dataset}")
    print(f"[nse:{dataset}] +{sum(len(f) for f in new):,} rows from {len(new)} new day(s); total {len(df):,}")
    return df


# ---------------------------------------------------------------------------
# Repository: one object holding every raw table
# ---------------------------------------------------------------------------
class DataRepository:
    """Loads all raw tables either from the internet (incrementally) or disk.

    regime="download": update every source from its API/archive, then save.
    regime="file":     only read the parquet files already in ``data/raw``
                       (e.g. a snapshot downloaded from Google Drive).
    """

    TABLES = ("universe", "stocks", "indexes", "fred", "nse_delivery", "nse_fii")

    def __init__(self) -> None:
        self.universe = self.stocks = self.indexes = self.fred = None
        self.nse_delivery = self.nse_fii = None

    def update(self) -> "DataRepository":
        self.universe = load_universe(refresh=True)
        self.indexes = update_yahoo("indexes", list(C.INDEX_TICKERS))
        self.stocks = update_yahoo("stocks", self.universe.ticker.tolist())
        self.fred = update_fred()
        # NSE trading calendar = dates on which the NIFTY 50 index traded
        days = pd.DatetimeIndex(sorted(self.indexes.loc[self.indexes.Ticker == "^NSEI", "Date"].unique()))
        self.nse_delivery = update_nse("delivery", days)
        self.nse_fii = update_nse("fii", days)
        return self

    def load(self) -> "DataRepository":
        for name in self.TABLES:
            df = _read(name)
            if df is None:
                raise FileNotFoundError(
                    f"{C.RAW_DIR / name}.parquet missing - run with --regime download "
                    "or unpack the data snapshot (see README)"
                )
            setattr(self, name, df)
        return self

    def summary(self) -> pd.DataFrame:
        rows = []
        for name in self.TABLES:
            df = getattr(self, name)
            dates = df["Date"] if "Date" in df else pd.Series(dtype="datetime64[ns]")
            rows.append({"table": name, "rows": len(df), "cols": df.shape[1],
                         "from": dates.min(), "to": dates.max()})
        return pd.DataFrame(rows)
