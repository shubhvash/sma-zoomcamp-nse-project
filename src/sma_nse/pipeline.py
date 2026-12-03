"""End-to-end workflow: download -> transform -> train/load -> predict -> simulate -> latest trades.

Command line (installed as ``sma-nse`` by uv):

    uv run sma-nse --regime download              # incremental data update + full run
    uv run sma-nse --regime file                  # use parquet files already in data/raw
    uv run sma-nse --regime download --no-train   # daily cron: new data, reuse models
    uv run sma-nse --regime file --skip-sim       # quick: predictions only

Outputs are written to data/outputs/ and read by the FastAPI backend.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field

import pandas as pd

from . import config as C
from . import features as F
from . import models as M
from . import simulate as S
from .data import DataRepository


@dataclass
class PipelineResult:
    repo: DataRepository
    features: pd.DataFrame
    dataset: M.Dataset
    results: dict
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    vector_summary: pd.DataFrame | None = None
    strategy_metrics: pd.DataFrame | None = None
    equity_curves: pd.DataFrame | None = None
    trades: dict = field(default_factory=dict)
    latest_signals: pd.DataFrame | None = None
    valid_equity_curves: pd.DataFrame | None = None
    best_strategy: str | None = None


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def step_data(regime: str) -> DataRepository:
    repo = DataRepository()
    if regime == "download":
        _log("Step 1: downloading / incrementally updating all sources")
        repo.update()
    else:
        _log("Step 1: loading raw tables from disk (file regime)")
        from .snapshot import ensure_local_data
        ensure_local_data()  # downloads the Google Drive snapshot if data/raw is empty
        repo.load()
    _log("\n" + repo.summary().to_string(index=False))
    return repo


def step_features(repo: DataRepository, rebuild: bool = True) -> pd.DataFrame:
    if rebuild:
        _log("Step 2: building the combined feature table")
        df = F.build_features(repo)
        F.save_features(df)
    else:
        _log("Step 2: loading the feature table from disk")
        df = F.load_features()
    _log(f"features: {df.shape[0]:,} rows x {df.shape[1]} cols, {df.Date.min():%Y-%m-%d}..{df.Date.max():%Y-%m-%d}")
    return df


def step_models(ds: M.Dataset, train: bool) -> dict:
    if train:
        _log("Step 3: tuning + training DecisionTree, RandomForest, PyTorch MLP")
        results = M.tune_and_train(ds)
        M.save_models(results, ds)
    else:
        _log("Step 3: loading trained models")
        results = M.load_models()
        missing = set(results["features"]) - set(ds.features)
        if missing:
            raise ValueError(f"feature mismatch with saved models (retrain needed): {sorted(missing)[:5]}")
        ds.features = results["features"]
    return results


def latest_signals(pred: pd.DataFrame, thresholds: dict, model: str = "rf", top_n: int = 10) -> pd.DataFrame:
    """Top predictions for the most recent date: the trades to place at the next open.

    ``model`` is the model of the strategy chosen on the validation period.
    """
    last = pred.Date.max()
    col, thr = f"pred_{model}", thresholds.get(model, 0.5)
    cols = ["Date", "Symbol", "industry", "Close", col, f"{col}_rank", "pred_ens", "pred_rf", "pred_mlp",
            "pred_dt", "deliv_pct", "indiavix_level", "nifty50_close_to_sma200"]
    cols = list(dict.fromkeys(cols))
    out = pred[pred.Date == last].sort_values(col, ascending=False)[cols].head(top_n).copy()
    out["action"] = (out[col] >= thr).map({True: "BUY at next open, hold 5 days", False: "watch"})
    out["model"], out["threshold"] = model, thr
    return out


def _strategy_model(strategy: str | None) -> str:
    for cfg in S.DEFAULT_STRATEGIES:
        if cfg.name == strategy:
            return cfg.pred_col.removeprefix("pred_")
    return "rf"


def run(regime: str = "file", train: bool = True, rebuild_features: bool = True,
        simulate: bool = True) -> PipelineResult:
    repo = step_data(regime)
    feats = step_features(repo, rebuild=rebuild_features)
    ds = M.prepare_dataset(feats)
    results = step_models(ds, train)

    _log("Step 4: predicting every row")
    pred = M.predict_all(ds, results)
    metrics = M.metrics_table(pred, results)
    _log("\n" + metrics.to_string(index=False))

    res = PipelineResult(repo, feats, ds, results, pred, metrics)
    if simulate:
        _log("Step 5: vector simulations")
        pred, res.vector_summary = S.vector_simulation(pred)
        res.predictions = pred
        _log("\n" + res.vector_summary.to_string(index=False))
        _log("Step 5b: exact simulations - valid period (strategy choice) and test period (evaluation)")
        metrics_all, curves_all, trades_all = [], {}, {}
        for period in ("valid", "test"):
            span = pred.loc[pred.split == period, "Date"]
            end = None if period == "test" else str(span.max().date())  # positions open at the end are closed
            curves, m, tr = S.run_strategies(pred, repo.stocks, repo.indexes, results["thresholds"],
                                             start=str(span.min().date()), end=end)
            metrics_all.append(m.assign(period=period))
            curves_all[period] = curves
            trades_all.update({(period, k): v for k, v in tr.items()})
        sm = pd.concat(metrics_all, ignore_index=True)
        # the "best" strategy is chosen on the VALID period only (highest Sharpe, min. trade count)
        # only strategies with enough valid trades to be judged (Sharpe of a handful of trades is noise)
        cand = sm[(sm.period == "valid") & (sm.strategy != "NIFTY50 buy&hold") & (sm.trades >= C.MIN_VALID_TRADES)]
        best = cand.sort_values("sharpe", ascending=False).strategy.iloc[0]
        sm["chosen_on_valid"] = sm.strategy == best
        res.strategy_metrics = sm
        res.equity_curves = curves_all["test"]
        res.valid_equity_curves = curves_all["valid"]
        res.trades = {k[1]: v for k, v in trades_all.items() if k[0] == "test"}
        res.best_strategy = best
        _log(f"best strategy on valid (by Sharpe): {best}\n" + sm.to_string(index=False))

    if res.best_strategy is None:  # no simulation in this run: reuse the last choice
        info = C.OUTPUT_DIR / "run_info.json"
        res.best_strategy = json.loads(info.read_text()).get("best_strategy_on_valid") if info.exists() else None
    res.latest_signals = latest_signals(pred, results["thresholds"], model=_strategy_model(res.best_strategy))
    _log("Step 6: latest signals (for the next trading day)\n" + res.latest_signals.to_string(index=False))
    persist_outputs(res)
    return res


def persist_outputs(res: PipelineResult) -> None:
    out = C.OUTPUT_DIR
    keep = [c for c in res.predictions.columns if not c.startswith("sim")]
    res.predictions[keep].to_parquet(out / "predictions.parquet", index=False)
    res.metrics.to_csv(out / "model_metrics.csv", index=False)
    res.latest_signals.to_csv(out / "latest_signals.csv", index=False)
    if res.vector_summary is not None:
        res.vector_summary.to_csv(out / "vector_simulation.csv", index=False)
    if res.strategy_metrics is not None:
        res.strategy_metrics.to_csv(out / "strategy_metrics.csv", index=False)
        res.equity_curves.rename_axis("Date").reset_index().to_parquet(out / "equity_curves.parquet", index=False)
        res.valid_equity_curves.rename_axis("Date").reset_index().to_parquet(out / "equity_curves_valid.parquet", index=False)
        trades = pd.concat([t.assign(strategy=k) for k, t in res.trades.items() if len(t)], ignore_index=True)
        trades.to_parquet(out / "trades.parquet", index=False)
    (out / "run_info.json").write_text(json.dumps({
        "run_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "last_data_date": str(res.predictions.Date.max().date()),
        "thresholds": res.results["thresholds"],
        "best_strategy_on_valid": res.best_strategy,
        "rows": int(len(res.features)),
        "n_features": len(res.dataset.features),
        "raw_rows": {r["table"]: int(r["rows"]) for r in res.repo.summary().to_dict("records")},
    }, indent=2, default=str))
    _log(f"outputs written to {out}")


def cli() -> None:
    ap = argparse.ArgumentParser(description="NSE NIFTY 100 weekly ML trading pipeline")
    ap.add_argument("--regime", choices=["download", "file"], default="file",
                    help="download = update data from APIs/archives; file = use data/raw parquet files")
    ap.add_argument("--no-train", action="store_true", help="reuse saved models (daily inference)")
    ap.add_argument("--no-rebuild-features", action="store_true", help="load data/processed/features.parquet")
    ap.add_argument("--skip-sim", action="store_true", help="skip the simulations")
    a = ap.parse_args()
    run(regime=a.regime, train=not a.no_train, rebuild_features=not a.no_rebuild_features,
        simulate=not a.skip_sim)


if __name__ == "__main__":
    cli()
