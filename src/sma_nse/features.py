"""Feature engineering: combine every source into ONE modelling table.

Row = (Date, Ticker) for NIFTY 100 stocks.

Timing / look-ahead rules (important for honest backtests):
* A row dated ``t`` is built only from information available after the NSE
  close on day ``t``: NSE delivery and FII files are published that evening.
* US / global series (S&P 500, VIX, Brent, gold, FRED daily rates) close
  *after* Indian markets, so they are lagged by one trading day.
* Monthly FRED series are lagged by one month (publication delay).
* The target buys at the NEXT day's open and sells at the close
  ``HORIZON_DAYS`` trading days later: growth_future_5d = Close[t+5] / Open[t+1].

Feature sets (exported in ``FEATURE_SETS``):
  GROWTH, TECH_INDICATORS, TECH_PATTERNS, CUSTOM_NUMERICAL, DELIVERY, FII,
  MACRO, SECTOR, CATEGORICAL (-> DUMMIES), TO_PREDICT
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import talib
from talib import abstract
from tqdm import tqdm

from . import config as C
from .data import DataRepository

GROWTH_WINDOWS = [1, 3, 5, 10, 21, 63, 126, 252]

# TA-Lib indicators used in the course lectures (momentum, volume,
# volatility, cycle, price transforms). Output names are prefixed "ta_".
TA_FUNCS = [
    "ADX", "ADXR", "APO", "AROON", "AROONOSC", "BOP", "CCI", "CMO", "DX", "MACD",
    "MFI", "MINUS_DI", "MOM", "PLUS_DI", "PLUS_DM", "PPO", "ROC", "RSI", "STOCH",
    "STOCHF", "STOCHRSI", "TRIX", "ULTOSC", "WILLR", "AD", "ADOSC", "OBV", "ATR",
    "NATR", "HT_DCPERIOD", "HT_DCPHASE", "HT_PHASOR", "HT_SINE", "HT_TRENDMODE",
]
CDL_FUNCS = talib.get_function_groups()["Pattern Recognition"]

CATEGORICAL = ["Month", "Weekday", "Ticker", "industry",
               # binned / transformed numeric features (one dummy set each)
               "rsi_bin", "indiavix_regime", "deliv_pct_bin", "dist_52w_low_bin",
               "growth_252d_bin", "fii_idx_fut_net_sign", "trend_regime"]


# ---------------------------------------------------------------------------
# Per-ticker features
# ---------------------------------------------------------------------------
def _ticker_features(df: pd.DataFrame) -> pd.DataFrame:
    """Price/volume features for a single ticker (sorted by Date)."""
    df = df.sort_values("Date").copy()
    # Adjust OHLC with the Adj Close / Close factor (dividends, splits)
    factor = (df["Adj Close"] / df["Close"]).fillna(1.0)
    o, h, l, c = (df[k] * factor for k in ("Open", "High", "Low", "Close"))
    v = df["Volume"].astype("float64")
    df["adj_open"], df["adj_close"] = o, c

    out = {}
    for w in GROWTH_WINDOWS:
        out[f"growth_{w}d"] = c / c.shift(w)

    # ---- targets (future) ----
    fut_close = c.shift(-C.HORIZON_DAYS)
    next_open = o.shift(-1)
    out[C.TARGET_RETURN_COL] = fut_close / next_open
    out[C.TARGET_COL] = (out[C.TARGET_RETURN_COL] > 1).astype("float64")
    out[C.TARGET_COL] = out[C.TARGET_COL].where(fut_close.notna())  # NaN for last days
    out["growth_future_1d_open"] = next_open / c  # overnight gap (for simulation only)

    # ---- custom numerical ----
    ret = c.pct_change()
    out["volatility_20d"] = ret.rolling(20).std() * np.sqrt(252)
    out["volatility_60d"] = ret.rolling(60).std() * np.sqrt(252)
    out["high_minus_low_relative"] = (h - l) / c
    out["gap_open"] = o / c.shift(1) - 1
    out["ln_volume"] = np.log(v.where(v > 0))
    out["volume_ratio_20d"] = v / v.rolling(20).mean()
    for w in (10, 20, 50, 200):
        out[f"close_to_sma{w}"] = c / c.rolling(w).mean()
    out["sma50_to_sma200"] = c.rolling(50).mean() / c.rolling(200).mean()
    out["dist_52w_high"] = c / c.rolling(252).max() - 1
    out["dist_52w_low"] = c / c.rolling(252).min() - 1

    # ---- TA-Lib indicators ----
    inputs = {"open": o.values, "high": h.values, "low": l.values, "close": c.values,
              "volume": v.values}
    for name in TA_FUNCS:
        res = abstract.Function(name)(inputs)
        if isinstance(res, list):
            outputs = abstract.Function(name).output_names
            for oname, arr in zip(outputs, res):
                out[f"ta_{name.lower()}_{oname.lower()}"] = arr
        else:
            out[f"ta_{name.lower()}"] = res
    for name in CDL_FUNCS:
        out[name.lower()] = getattr(talib, name)(o.values, h.values, l.values, c.values)

    feats = pd.DataFrame(out, index=df.index)
    return pd.concat([df, feats], axis=1)


# ---------------------------------------------------------------------------
# NSE delivery features
# ---------------------------------------------------------------------------
def _delivery_features(deliv: pd.DataFrame, symbols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (per-stock delivery features, market-wide delivery features)."""
    d = deliv.dropna(subset=["deliv_pct"]).sort_values(["symbol", "Date"]).copy()
    g = d.groupby("symbol")["deliv_pct"]
    d["_ma20_all"] = g.transform(lambda s: s.rolling(20, min_periods=10).mean())

    # Market-wide: computed over ALL NSE equities (~1,500-2,000 per day)
    mkt = d.groupby("Date").agg(
        mkt_deliv_pct_median=("deliv_pct", "median"),
        mkt_traded_qty=("traded_qty", "sum"),
        mkt_deliv_qty=("deliv_qty", "sum"),
    )
    mkt["mkt_deliv_ratio"] = mkt.mkt_deliv_qty / mkt.mkt_traded_qty
    mkt["mkt_deliv_breadth"] = (d.deliv_pct > d._ma20_all).groupby(d.Date).mean()
    r = mkt.mkt_deliv_ratio
    mkt["mkt_deliv_ratio_z60"] = (r - r.rolling(60).mean()) / r.rolling(60).std()
    mkt["mkt_traded_qty_ratio20"] = mkt.mkt_traded_qty / mkt.mkt_traded_qty.rolling(20).mean()
    mkt = mkt.drop(columns=["mkt_traded_qty", "mkt_deliv_qty"]).reset_index()

    # Per-stock features (universe stocks only)
    s = d[d.symbol.isin(symbols)].copy()
    gs = s.groupby("symbol")
    roll = lambda col, w, fn: gs[col].transform(lambda x: getattr(x.rolling(w, min_periods=max(2, w // 2)), fn)())
    s["deliv_pct_ma5"] = roll("deliv_pct", 5, "mean")
    s["deliv_pct_ma20"] = roll("deliv_pct", 20, "mean")
    m60, sd60 = roll("deliv_pct", 60, "mean"), roll("deliv_pct", 60, "std")
    s["deliv_pct_z60"] = (s.deliv_pct - m60) / sd60
    s["deliv_pct_ma5_to_ma20"] = s.deliv_pct_ma5 / s.deliv_pct_ma20
    s["deliv_pct_chg5"] = s.deliv_pct - gs["deliv_pct"].shift(5)
    s["deliv_qty_ratio20"] = s.deliv_qty / roll("deliv_qty", 20, "mean")
    s["traded_qty_ratio20"] = s.traded_qty / roll("traded_qty", 20, "mean")
    s["deliv_qty_ln"] = np.log(s.deliv_qty.where(s.deliv_qty > 0))
    s["deliv_pct_cs_rank"] = s.groupby("Date").deliv_pct.rank(pct=True)
    s = s.drop(columns=["_ma20_all", "traded_qty"])
    return s.rename(columns={"symbol": "Symbol"}), mkt


# ---------------------------------------------------------------------------
# NSE FII derivatives features
# ---------------------------------------------------------------------------
def _fii_features(fii: pd.DataFrame) -> pd.DataFrame:
    f = fii.sort_values("Date").drop_duplicates("Date").set_index("Date")
    out = pd.DataFrame(index=f.index)
    for seg in ("idx_fut", "idx_opt", "stk_fut", "stk_opt"):
        buy, sell = f[f"fii_{seg}_buy_contracts"], f[f"fii_{seg}_sell_contracts"]
        oi = f[f"fii_{seg}_oi_contracts"]
        out[f"fii_{seg}_buy_sell_ratio"] = buy / sell
        out[f"fii_{seg}_net_contracts_to_oi"] = (buy - sell) / oi
        out[f"fii_{seg}_oi_chg1"] = oi.pct_change()
        out[f"fii_{seg}_oi_chg5"] = oi.pct_change(5)
    # Futures money flows (crore INR) are comparable through time
    for seg in ("idx_fut", "stk_fut"):
        net = f[f"fii_{seg}_buy_cr"] - f[f"fii_{seg}_sell_cr"]
        out[f"fii_{seg}_net_cr"] = net
        out[f"fii_{seg}_net_cr_5d"] = net.rolling(5).sum()
        out[f"fii_{seg}_net_cr_z60"] = (net - net.rolling(60).mean()) / net.rolling(60).std()
    out["fii_idx_fut_net_sign"] = np.sign(out.fii_idx_fut_net_cr_5d).map({1: "buying", -1: "selling", 0: "flat"})
    return out.replace([np.inf, -np.inf], np.nan).reset_index()


# ---------------------------------------------------------------------------
# Macro / market features (Yahoo indexes + FRED)
# ---------------------------------------------------------------------------


def _macro_features(indexes: pd.DataFrame, fred: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    px = indexes.pivot_table(index="Date", columns="Ticker", values="Adj Close")
    px = px.reindex(calendar).ffill()
    cols = {}
    for name in px.columns:
        s = px[name].shift(1) if name in C.GLOBAL_LAGGED else px[name]  # global closes after NSE
        if name in ("vix", "indiavix"):
            cols[f"{name}_level"] = s
            cols[f"{name}_chg5"] = s / s.shift(5) - 1
        else:
            for w in (1, 5, 21, 63):
                cols[f"{name}_growth_{w}d"] = s / s.shift(w)
    out = pd.DataFrame(cols, index=calendar)
    nifty = px["nifty50"]
    out["nifty50_close_to_sma200"] = nifty / nifty.rolling(200).mean()
    out["nifty50_volatility_20d"] = nifty.pct_change().rolling(20).std() * np.sqrt(252)

    fr = fred.set_index("Date").sort_index()
    daily = fr[["us_10y_yield", "us_2y_yield", "fed_funds"]].ffill()
    daily = daily.reindex(daily.index.union(calendar)).ffill().shift(1).reindex(calendar)
    monthly = fr[["india_10y_yield"]].dropna()
    monthly.index = monthly.index + pd.offsets.MonthEnd(1) + pd.Timedelta(days=1)  # available next month
    monthly = monthly.reindex(monthly.index.union(calendar)).ffill().reindex(calendar)
    out = out.join(daily).join(monthly)
    out["us_yield_curve_10y_2y"] = out.us_10y_yield - out.us_2y_yield
    out["india_us_10y_spread"] = out.india_10y_yield - out.us_10y_yield
    return out.rename_axis("Date").reset_index()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def build_features(repo: DataRepository) -> pd.DataFrame:
    uni = repo.universe

    # 1) per-ticker technical features
    frames = []
    stocks = repo.stocks.dropna(subset=["Close"])
    for ticker, g in tqdm(stocks.groupby("Ticker"), desc="ticker features"):
        if len(g) < 260:
            continue
        frames.append(_ticker_features(g))
    df = pd.concat(frames, ignore_index=True)
    df["Symbol"] = df.Ticker.str.removesuffix(".NS")
    df = df.merge(uni[["symbol", "industry"]].rename(columns={"symbol": "Symbol"}), on="Symbol", how="left")

    calendar = pd.DatetimeIndex(sorted(df.Date.unique()))

    # 2) NSE delivery (per stock + market) 3) FII  4) macro
    # delivery rows carry the symbol of that day -> join on raw_symbol (handles renames)
    deliv_stock, deliv_mkt = _delivery_features(repo.nse_delivery, df.raw_symbol.unique().tolist())
    deliv_stock = deliv_stock.rename(columns={"Symbol": "raw_symbol"})
    df = df.merge(deliv_stock, on=["Date", "raw_symbol"], how="left")
    df = df.merge(deliv_mkt, on="Date", how="left")
    df = df.merge(_fii_features(repo.nse_fii), on="Date", how="left")
    df = df.merge(_macro_features(repo.indexes, repo.fred, calendar), on="Date", how="left")

    df = df.copy()  # consolidate after the merges (avoids pandas fragmentation warnings)

    # 5) cross-sectional / relative features
    df["rel_strength_21d"] = df.growth_21d / df.nifty50_growth_21d
    df["rel_strength_63d"] = df.growth_63d / df.nifty50_growth_63d
    df["growth_5d_cs_rank"] = df.groupby("Date").growth_5d.rank(pct=True)

    # 5b) sector-relative features: each stock vs its NSE sector index
    df["sector_index"] = df.industry.map(C.SECTOR_INDEX).fillna(C.DEFAULT_SECTOR_INDEX)
    for w in (5, 21, 63):
        sector_growth = pd.Series(np.nan, index=df.index)
        for name in df.sector_index.unique():
            col = f"{name}_growth_{w}d"
            if col in df:
                m = df.sector_index == name
                sector_growth[m] = df.loc[m, col]
        df[f"sector_growth_{w}d"] = sector_growth
        df[f"rel_sector_{w}d"] = df[f"growth_{w}d"] / sector_growth
    df["sector_cs_rank_21d"] = df.groupby(["Date", "sector_index"]).growth_21d.rank(pct=True)
    df = df.drop(columns="sector_index")
    df["growth_future_5d_excess"] = df[C.TARGET_RETURN_COL] / (
        df.groupby("Date")[C.TARGET_RETURN_COL].transform("mean"))

    # 6) calendar + binned (dummy) features
    df["Month"] = df.Date.dt.month_name()
    df["Weekday"] = df.Date.dt.day_name()
    df["rsi_bin"] = pd.cut(df.ta_rsi, [0, 30, 45, 55, 70, 100], labels=["lt30", "30_45", "45_55", "55_70", "gt70"])
    df["indiavix_regime"] = pd.cut(df.indiavix_level, [0, 13, 17, 22, 300], labels=["calm", "normal", "elevated", "panic"])
    df["deliv_pct_bin"] = pd.cut(df.deliv_pct, [0, 30, 45, 60, 101], labels=["lt30", "30_45", "45_60", "gt60"])
    df["dist_52w_low_bin"] = pd.cut(df.dist_52w_low, [-1, 0.05, 0.15, 0.4, 100], labels=["near_low", "5_15", "15_40", "far"])
    df["growth_252d_bin"] = pd.cut(df.growth_252d, [0, 0.8, 1.0, 1.2, 1.5, 100], labels=["lt-20", "-20_0", "0_20", "20_50", "gt50"])
    df["trend_regime"] = np.where(df.nifty50_close_to_sma200 > 1, "bull", "bear")
    for col in CATEGORICAL:
        df[col] = df[col].astype("string").fillna("NA")

    df = df[df.Date >= pd.Timestamp(C.MODEL_START)].reset_index(drop=True)
    return df.replace([np.inf, -np.inf], np.nan)


_MACRO_PREFIXES = tuple(f"{n}_" for n in list(C.NSE_INDEXES.values()) + list(C.YAHOO_GLOBAL.values())) + (
    "us_", "fed_", "india_")


def feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    """Named feature groups (as in the lectures)."""
    cols = df.columns
    sets = {
        "GROWTH": [f"growth_{w}d" for w in GROWTH_WINDOWS],
        "TECH_INDICATORS": [c for c in cols if c.startswith("ta_")],
        "TECH_PATTERNS": [c for c in cols if c.startswith("cdl")],
        "CUSTOM_NUMERICAL": ["volatility_20d", "volatility_60d", "high_minus_low_relative", "gap_open",
                             "ln_volume", "volume_ratio_20d", "close_to_sma10", "close_to_sma20",
                             "close_to_sma50", "close_to_sma200", "sma50_to_sma200", "dist_52w_high",
                             "dist_52w_low", "rel_strength_21d", "rel_strength_63d", "growth_5d_cs_rank"],
        "DELIVERY": [c for c in cols if c.startswith(("deliv_", "mkt_deliv", "mkt_traded"))],
        "FII": [c for c in cols if c.startswith("fii_") and c != "fii_idx_fut_net_sign"],
        "MACRO": [c for c in cols if c.startswith(_MACRO_PREFIXES)],
        "SECTOR": [c for c in cols if c.startswith(("sector_", "rel_sector_"))],
        "CATEGORICAL": CATEGORICAL,
        "TO_PREDICT": [C.TARGET_COL, C.TARGET_RETURN_COL, "growth_future_5d_excess"],
    }
    for k in ("DELIVERY", "FII", "MACRO", "SECTOR"):  # binned versions are categorical, not numeric
        sets[k] = [c for c in sets[k] if c not in CATEGORICAL]
    sets["NUMERICAL"] = [c for k in ("GROWTH", "TECH_INDICATORS", "TECH_PATTERNS", "CUSTOM_NUMERICAL",
                                     "DELIVERY", "FII", "MACRO", "SECTOR") for c in sets[k]]
    return sets


def save_features(df: pd.DataFrame) -> None:
    df.to_parquet(C.PROCESSED_DIR / "features.parquet", index=False)


def load_features() -> pd.DataFrame:
    return pd.read_parquet(C.PROCESSED_DIR / "features.parquet")
