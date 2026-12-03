"""FastAPI backend serving the pipeline outputs (data/outputs/*).

Run:  uv run uvicorn api.main:app --reload --port 8000
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
from datetime import datetime

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from sma_nse import config as C

app = FastAPI(title="NSE NIFTY 100 ML trading API", version="0.1.0",
              description="Predictions, signals and backtest results of the weekly NIFTY 100 strategy.")

_refresh_state = {"running": False, "started_at": None, "finished_at": None, "returncode": None}


def _read(name: str) -> pd.DataFrame:
    path = C.OUTPUT_DIR / name
    if not path.exists():
        raise HTTPException(404, f"{name} not found - run the pipeline first (uv run sma-nse)")
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def _records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", date_format="iso"))


@app.get("/health")
def health():
    info = C.OUTPUT_DIR / "run_info.json"
    return {"status": "ok", "run_info": json.loads(info.read_text()) if info.exists() else None,
            "refresh": _refresh_state}


@app.get("/signals/latest")
def latest_signals():
    """Top-ranked stocks for the next trading day (BUY = ensemble probability above threshold)."""
    return _records(_read("latest_signals.csv"))


@app.get("/predictions")
def predictions(symbol: str | None = None, days: int = Query(30, ge=1, le=2000), top: int | None = None):
    """Model probabilities for the last `days` trading days (optionally one symbol / top-N per day)."""
    df = _read("predictions.parquet")
    df = df[df.Date >= df.Date.drop_duplicates().nlargest(days).min()]
    if symbol:
        df = df[df.Symbol == symbol.upper()]
    if top:
        df = df[df.pred_ens_rank <= top]
    cols = ["Date", "Symbol", "industry", "Close", "pred_dt", "pred_rf", "pred_mlp", "pred_ens",
            "pred_ens_rank", "pred_ens_rule", "growth_future_5d", "split"]
    return _records(df[cols].sort_values(["Date", "pred_ens_rank"]))


@app.get("/metrics/models")
def model_metrics():
    return _records(_read("model_metrics.csv"))


@app.get("/metrics/strategies")
def strategy_metrics():
    return _records(_read("strategy_metrics.csv"))


@app.get("/metrics/vector")
def vector_metrics():
    return _records(_read("vector_simulation.csv"))


@app.get("/equity")
def equity_curves():
    return _records(_read("equity_curves.parquet"))


@app.get("/trades")
def trades(strategy: str | None = None, last: int = Query(50, ge=1, le=5000)):
    df = _read("trades.parquet")
    if strategy:
        df = df[df.strategy == strategy]
    return _records(df.sort_values("exit_date").tail(last))


def _run_pipeline(args: list[str]) -> None:
    _refresh_state.update(running=True, started_at=datetime.now().isoformat(timespec="seconds"),
                          finished_at=None, returncode=None)
    proc = subprocess.run([sys.executable, "-m", "sma_nse.pipeline", *args])
    _refresh_state.update(running=False, finished_at=datetime.now().isoformat(timespec="seconds"),
                          returncode=proc.returncode)


@app.post("/refresh")
def refresh(retrain: bool = False):
    """Download the latest data and recompute predictions in the background."""
    if _refresh_state["running"]:
        raise HTTPException(409, "a refresh is already running")
    args = ["--regime", "download"] + ([] if retrain else ["--no-train"])
    threading.Thread(target=_run_pipeline, args=(args,), daemon=True).start()
    return {"started": True, "args": args}
