"""Trading simulations.

1. Vector simulations (as in the lectures): every signal invests a fixed
   amount for one 5-day holding period; fast, approximate returns on capital.
   Produces sim<k>_<name>_* columns for every prediction row.

2. Exact (event-driven) simulation: walks day by day with a real cash
   balance, reinvests gains, limits concurrent positions, enters at the next
   day's open, exits after HORIZON_DAYS at the close, or earlier on a
   stop-loss / take-profit touched by the daily low/high. Supports
   probability-weighted sizing and a market-regime filter.

3. Performance metrics: CAGR, Sharpe, Sortino, max drawdown, win rate,
   exposure, versus the NIFTY 50 index buy-and-hold benchmark.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from . import config as C

TRADING_DAYS = 252
RISK_FREE = 0.065  # approx. Indian 91-day T-bill yield, used for Sharpe/Sortino


# ---------------------------------------------------------------------------
# 1) Vector simulations
# ---------------------------------------------------------------------------
VECTOR_STRATEGIES = {
    # name: function(pred_df) -> boolean Series (which rows to trade)
    "dt_rule": lambda d: d.pred_dt_rule == 1,
    "rf_rule": lambda d: d.pred_rf_rule == 1,
    "mlp_rule": lambda d: d.pred_mlp_rule == 1,
    "ens_rule": lambda d: d.pred_ens_rule == 1,
    "ens_top3": lambda d: d.pred_ens_rank <= 3,
    "ens_top1": lambda d: d.pred_ens_rank <= 1,
    "ens_rule_bull_only": lambda d: (d.pred_ens_rule == 1) & (d.nifty50_close_to_sma200 > 1),
}


def vector_simulation(pred: pd.DataFrame, invest_per_trade: float = 10_000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (pred with sim columns, summary table by split)."""
    pred = pred.copy()
    rows = []
    n_days = pred.groupby("split").Date.nunique()
    for k, (name, rule) in enumerate(VECTOR_STRATEGIES.items(), start=1):
        col = f"sim{k}_{name}"
        trade = rule(pred).fillna(False) & pred[C.TARGET_RETURN_COL].notna()
        gross = np.where(trade, invest_per_trade * (pred[C.TARGET_RETURN_COL] - 1), 0.0)
        fees = np.where(trade, invest_per_trade * C.COST_PER_SIDE * 2, 0.0)
        pred[f"{col}_trade"] = trade.astype(int)
        pred[f"{col}_net"] = gross - fees
        for split in ("valid", "test"):
            m = pred.split == split
            t = pred.loc[m, f"{col}_trade"].sum()
            net = pred.loc[m, f"{col}_net"].sum()
            days = n_days.get(split, 1)
            # capital needed: average trades per day x invested amount x holding period
            capital = invest_per_trade * (t / days) * C.HORIZON_DAYS * 1.0
            years = days / TRADING_DAYS
            ret_on_cap = net / capital if capital else np.nan
            rows.append({
                "strategy": col, "split": split, "trades": int(t),
                "precision": round(float(pred.loc[m & trade, C.TARGET_COL].mean()), 4) if t else np.nan,
                "avg_trade_net_%": round(100 * net / (t * invest_per_trade), 3) if t else np.nan,
                "net_profit": round(net), "approx_capital": round(capital),
                "approx_CAGR_%": round(100 * ((1 + ret_on_cap) ** (1 / years) - 1), 2) if capital else np.nan,
            })
    return pred, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2) Exact simulation
# ---------------------------------------------------------------------------
@dataclass
class StrategyConfig:
    name: str
    pred_col: str = "pred_ens"
    threshold: float = 0.55           # minimum probability to consider a trade
    max_positions: int = C.MAX_POSITIONS  # concurrent positions
    max_new_per_day: int = C.MAX_NEW_PER_DAY
    stop_loss: float | None = None    # e.g. 0.05 -> exit at -5% (intraday low touch)
    take_profit: float | None = None  # e.g. 0.08
    prob_sizing: bool = False         # scale position by (p - thr) confidence
    regime_filter: str | None = None  # "bull" (NIFTY > 200DMA) or "no_panic" (India VIX < 22)
    horizon: int = C.HORIZON_DAYS


def _price_panel(stocks: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Adjusted OHLC per field: DataFrame (Date x Ticker)."""
    s = stocks.copy()
    f = (s["Adj Close"] / s["Close"]).fillna(1.0)
    for k in ("Open", "High", "Low", "Close"):
        s[k] = s[k] * f
    return {k: s.pivot_table(index="Date", columns="Ticker", values=k) for k in ("Open", "High", "Low", "Close")}


def exact_simulation(pred: pd.DataFrame, stocks: pd.DataFrame, cfg: StrategyConfig,
                     start: str, end: str | None = None,
                     capital: float = C.INITIAL_CAPITAL) -> tuple[pd.Series, pd.DataFrame]:
    """Day-by-day simulation. Returns (daily equity curve, trade log)."""
    px = _price_panel(stocks)
    dates = px["Close"].loc[start:end].index
    sig = pred[(pred.Date >= start) & (pred[cfg.pred_col] >= cfg.threshold)]
    if cfg.regime_filter == "bull":
        sig = sig[sig.nifty50_close_to_sma200 > 1]
    elif cfg.regime_filter == "no_panic":
        sig = sig[sig.indiavix_level < 22]
    sig = sig.sort_values(["Date", cfg.pred_col], ascending=[True, False])
    sig_by_day = {d: g for d, g in sig.groupby("Date")}

    cash, positions, trades, equity = capital, [], [], {}
    pending: list[tuple] = []  # orders decided at close t, executed at open t+1
    for i, day in enumerate(dates):
        o, h, l, c = (px[k].loc[day] for k in ("Open", "High", "Low", "Close"))

        # a) execute yesterday's buy orders at today's open
        for ticker, prob, weight in pending:
            price = o.get(ticker, np.nan)
            if np.isnan(price) or len(positions) >= cfg.max_positions:
                continue
            free = cfg.max_positions - len(positions)
            value = cash / free * weight
            value = min(value, cash)
            if value < 1000:
                continue
            shares = value / (price * (1 + C.COST_PER_SIDE))
            cash -= shares * price * (1 + C.COST_PER_SIDE)
            positions.append({"ticker": ticker, "entry_date": day, "entry_px": price,
                              "shares": shares, "prob": prob, "age": 0})
        pending = []

        # b) manage open positions (stop-loss / take-profit / time exit)
        still_open = []
        for p in positions:
            exit_px, reason = None, None
            lo, hi, cl, op = l.get(p["ticker"]), h.get(p["ticker"]), c.get(p["ticker"]), o.get(p["ticker"])
            if cfg.stop_loss and lo is not None and lo <= p["entry_px"] * (1 - cfg.stop_loss):
                stop = p["entry_px"] * (1 - cfg.stop_loss)
                exit_px, reason = (min(op, stop) if p["age"] > 0 else stop), "stop_loss"
            elif cfg.take_profit and hi is not None and hi >= p["entry_px"] * (1 + cfg.take_profit):
                tp = p["entry_px"] * (1 + cfg.take_profit)
                exit_px, reason = (max(op, tp) if p["age"] > 0 else tp), "take_profit"
            elif p["age"] >= cfg.horizon - 1 or i == len(dates) - 1:
                exit_px, reason = cl, "time"
            if exit_px is not None and not np.isnan(exit_px):
                proceeds = p["shares"] * exit_px * (1 - C.COST_PER_SIDE)
                cash += proceeds
                cost = p["shares"] * p["entry_px"] * (1 + C.COST_PER_SIDE)
                trades.append({**{k: p[k] for k in ("ticker", "entry_date", "entry_px", "prob")},
                               "exit_date": day, "exit_px": exit_px, "reason": reason,
                               "pnl": proceeds - cost, "return_%": 100 * (proceeds / cost - 1)})
            else:
                p["age"] += 1
                still_open.append(p)
        positions = still_open

        # c) mark-to-market
        equity[day] = cash + sum(p["shares"] * c.get(p["ticker"], p["entry_px"]) for p in positions)

        # d) new signals at today's close -> orders for tomorrow's open
        if day in sig_by_day:
            held = {p["ticker"] for p in positions}
            cands = sig_by_day[day][~sig_by_day[day].Ticker.isin(held)].head(cfg.max_new_per_day)
            for _, r in cands.iterrows():
                w = 1.0
                if cfg.prob_sizing:  # 0.5x .. 1.5x depending on confidence above threshold
                    w = float(np.clip(0.5 + (r[cfg.pred_col] - cfg.threshold) / 0.10, 0.5, 1.5))
                pending.append((r.Ticker, float(r[cfg.pred_col]), w))
    eq = pd.Series(equity, name=cfg.name)
    return eq, pd.DataFrame(trades)


# ---------------------------------------------------------------------------
# 3) Performance metrics
# ---------------------------------------------------------------------------
def performance(equity: pd.Series, trades: pd.DataFrame | None = None) -> dict:
    eq = equity.dropna()
    rets = eq.pct_change().dropna()
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1 if years > 0 else np.nan
    excess = rets - RISK_FREE / TRADING_DAYS
    sharpe = np.sqrt(TRADING_DAYS) * excess.mean() / rets.std() if rets.std() > 0 else np.nan
    downside = rets[rets < 0].std()
    sortino = np.sqrt(TRADING_DAYS) * excess.mean() / downside if downside > 0 else np.nan
    dd = eq / eq.cummax() - 1
    out = {
        "start": eq.index[0].date(), "end": eq.index[-1].date(),
        "final_value": round(float(eq.iloc[-1])),
        "total_return_%": round(100 * (eq.iloc[-1] / eq.iloc[0] - 1), 2),
        "CAGR_%": round(100 * cagr, 2),
        "volatility_%": round(100 * rets.std() * np.sqrt(TRADING_DAYS), 2),
        "sharpe": round(float(sharpe), 2), "sortino": round(float(sortino), 2),
        "max_drawdown_%": round(100 * dd.min(), 2),
    }
    if trades is not None and len(trades):
        out.update({"trades": len(trades), "win_rate_%": round(100 * (trades.pnl > 0).mean(), 1),
                    "avg_trade_%": round(trades["return_%"].mean(), 2),
                    "stop_losses": int((trades.reason == "stop_loss").sum())})
    return out


def benchmark_equity(indexes: pd.DataFrame, start: str, end: str | None = None,
                     capital: float = C.INITIAL_CAPITAL, ticker: str = "nifty50") -> pd.Series:
    s = indexes[indexes.Ticker == ticker].set_index("Date")["Adj Close"].loc[start:end]
    return (capital * s / s.iloc[0]).rename("NIFTY50 buy&hold")


DEFAULT_STRATEGIES = [
    # name, overrides. Thresholds default to the ensemble threshold chosen on valid.
    StrategyConfig("S1_ens_basic"),
    StrategyConfig("S2_ens_stop_tp", stop_loss=0.05, take_profit=0.08),
    StrategyConfig("S3_ens_prob_sizing_stop", stop_loss=0.05, prob_sizing=True),
    StrategyConfig("S4_ens_bull_regime_stop", stop_loss=0.05, regime_filter="bull"),
    StrategyConfig("S5_ens_concentrated", max_positions=3, max_new_per_day=1, stop_loss=0.05),
    StrategyConfig("S6_rf_basic", pred_col="pred_rf"),
    StrategyConfig("S7_mlp_basic", pred_col="pred_mlp"),
    StrategyConfig("S8_rf_stop_tp", pred_col="pred_rf", stop_loss=0.05, take_profit=0.08),
    StrategyConfig("S9_rf_prob_sizing_stop", pred_col="pred_rf", stop_loss=0.05, prob_sizing=True),
    StrategyConfig("S10_rf_no_panic_vix_stop", pred_col="pred_rf", stop_loss=0.05, regime_filter="no_panic"),
    StrategyConfig("S11_rf_bull_regime_stop", pred_col="pred_rf", stop_loss=0.05, regime_filter="bull"),
]


def run_strategies(pred: pd.DataFrame, stocks: pd.DataFrame, indexes: pd.DataFrame,
                   thresholds: dict, start: str, end: str | None = None,
                   strategies: list[StrategyConfig] | None = None):
    """Run every strategy + benchmark. Returns (equity curves DataFrame, metrics DataFrame, trades dict)."""
    curves, metrics, trade_logs = {}, [], {}
    for cfg in strategies or DEFAULT_STRATEGIES:
        model = cfg.pred_col.removeprefix("pred_")
        cfg = StrategyConfig(**{**asdict(cfg), "threshold": thresholds.get(model, cfg.threshold)})
        eq, tr = exact_simulation(pred, stocks, cfg, start, end)
        curves[cfg.name], trade_logs[cfg.name] = eq, tr
        metrics.append({"strategy": cfg.name, "threshold": cfg.threshold, **performance(eq, tr)})
    bench = benchmark_equity(indexes, start, end)
    curves[bench.name] = bench
    metrics.append({"strategy": bench.name, **performance(bench)})
    return pd.DataFrame(curves).ffill(), pd.DataFrame(metrics), trade_logs
