"""Generate the two project notebooks (then execute them with nbconvert).

    uv run python scripts/build_notebooks.py
    uv run jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

00_end_to_end_workflow.ipynb  - calls the package functions step by step
01_research.ipynb             - EDA, modelling, simulations, deep analysis
Both start with an optional Colab setup cell.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
REPO_URL = "https://github.com/shubhvash/sma-zoomcamp-nse-project.git"

COLAB_SETUP = f'''# --- Colab only: clone the repo + install (skipped when running locally with uv) ---
import os, sys
if "google.colab" in sys.modules:
    !git clone -q {REPO_URL} /content/sma-zoomcamp-nse-project || true
    %cd /content/sma-zoomcamp-nse-project
    !pip -q install -e .
    # Optional: keep data on Google Drive between sessions
    # from google.colab import drive; drive.mount("/content/drive")
    # os.environ["SMA_NSE_DATA_DIR"] = "/content/drive/MyDrive/sma-nse-data"
else:
    # local (uv run jupyter ...): make the repo root the working directory
    from pathlib import Path
    if Path.cwd().name == "notebooks":
        os.chdir("..")
print("working directory:", os.path.basename(os.getcwd()))'''


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


def end_to_end():
    cells = [
        md("""
# NIFTY 100 weekly ML trading: end-to-end workflow

This notebook runs the whole system using only functions from `src/sma_nse/`
(the same code the CLI `uv run sma-nse` and the cron job use):

1. **Data**: Hugging Face `tejhq/indian-markets` (NSE bhavcopy prices + delivery) + Yahoo Finance (indices) + FRED + NSE FII archive (all incremental)
2. **Transform**: one combined table with ~300 features
3. **Model**: tune and train DecisionTree, RandomForest, PyTorch MLP (or load saved models)
4. **Predict**: probabilities for every (date, stock)
5. **Simulate**: vector + exact simulations on the out-of-sample test period
6. **Latest trades**: what to buy at the next NSE open

Set `REGIME = "file"` to run only from parquet files on disk (fast, no downloads), or
`"download"` to fetch what is new first (first run ~6 min, later runs ~30 s).
"""),
        code(COLAB_SETUP),
        code('''
REGIME = "file"        # "download" -> incremental update from the internet; "file" -> data/raw only
TRAIN = True           # False -> load models from data/models
import pandas as pd
pd.set_option("display.width", 200, "display.max_columns", 40)
from sma_nse import pipeline as P, models as M, simulate as S
'''),
        md("## 1. Data"),
        code("repo = P.step_data(REGIME)\nrepo.summary()"),
        md("## 2. Transform: one combined feature table"),
        code("feats = P.step_features(repo, rebuild=True)\nfeats.shape"),
        code("ds = M.prepare_dataset(feats)\n{k: len(v) for k, v in ds.sets.items()}"),
        md("## 3. Models"),
        code("results = P.step_models(ds, train=TRAIN)\nresults['thresholds']"),
        md("## 4. Predictions + model quality (valid = 2023-24, test = 2025 onward, never used for choices)"),
        code("pred = M.predict_all(ds, results)\nM.metrics_table(pred, results)"),
        md("## 5. Simulations"),
        code("pred, vector = S.vector_simulation(pred)\nvector[vector.split == 'test']"),
        code('''
test_start = str(pred.loc[pred.split == "test", "Date"].min().date())
curves, strat_metrics, trades = S.run_strategies(pred, repo.stocks, repo.indexes, results["thresholds"], start=test_start)
strat_metrics
'''),
        code('ax = curves.plot(figsize=(12, 5), title="Out-of-sample equity (INR)"); ax.grid(alpha=.3)'),
        md("## 6. Latest signals: trades for the next trading day"),
        code("P.latest_signals(pred, results['thresholds'])"),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def research():
    cells = [
        md("""
# Research notebook: NIFTY 100 weekly ML strategy

Results of the research behind the pipeline, run on the saved pipeline outputs
(`uv run sma-nse` must have been run once). Sections:

1. Data sources and the combined dataset
2. EDA: target, India-specific features (delivery %, FII flows), correlations
3. Modelling: tuning, model comparison, feature importance
4. Trading simulations: vector + exact, benchmark comparison, rolling returns
5. Deep analysis: precision by ticker / industry / month / regime, wrong predictions
6. Findings and ideas for improvement
"""),
        code(COLAB_SETUP),
        code('''
import json, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sma_nse import config as C, features as F, models as M, simulate as S, pipeline as P
IMG = C.PROJECT_ROOT / "docs" / "img"; IMG.mkdir(parents=True, exist_ok=True)
from sma_nse.data import DataRepository
pd.set_option("display.width", 200, "display.max_columns", 40)
sns.set_theme(style="whitegrid")
repo = DataRepository().load()
feats = F.load_features()
pred = pd.read_parquet(C.OUTPUT_DIR / "predictions.parquet")
run_info = json.loads((C.OUTPUT_DIR / "run_info.json").read_text())
run_info
'''),
        md("## 1. Data sources"),
        code("repo.summary()"),
        code('''
sets = F.feature_sets(feats)
pd.DataFrame({"feature_set": list(sets), "n": [len(v) for v in sets.values()],
              "examples": [", ".join(v[:5]) for v in sets.values()]})
'''),
        md("""
Stock prices and the NSE delivery table come from the Hugging Face dataset `tejhq/indian-markets`
(official NSE bhavcopy, back-adjusted for splits/bonuses/dividends). The delivery table covers
**all** NSE equities (EQ series) every trading day since 2015: the >1M-record raw dataset.
It feeds per-stock features (NIFTY 100) and market-wide features (median delivery %, breadth).
"""),
        code("repo.nse_delivery.describe(include='all').T.head(6)"),
        md("## 2. EDA"),
        code('''
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
feats.growth_future_5d.clip(0.85, 1.15).hist(bins=100, ax=ax[0]); ax[0].set_title("5-day forward return (next open -> close t+5)")
feats.groupby(feats.Date.dt.year)[C.TARGET_COL].mean().plot.bar(ax=ax[1], title="Share of positive 5-day returns by year")
plt.tight_layout()
'''),
        code('''
num = sets["NUMERICAL"]
# Spearman = Pearson on ranks; corrwith avoids building the full 430x430 matrix
ranks = feats[num + [C.TARGET_RETURN_COL]].rank()
corr = ranks[num].corrwith(ranks[C.TARGET_RETURN_COL])
top = corr.abs().sort_values(ascending=False).head(25).index
corr[top].sort_values().plot.barh(figsize=(8, 8), title="Spearman correlation with 5-day forward return (top 25)");
'''),
        code('''
# India-specific: does high delivery % predict higher weekly returns?
tmp = feats.dropna(subset=["deliv_pct_z60", C.TARGET_RETURN_COL]).copy()
tmp["deliv_z_bucket"] = pd.qcut(tmp.deliv_pct_z60, 10, labels=False)
tmp["ret_up"] = tmp[C.TARGET_RETURN_COL] > 1
g = tmp.groupby(["deliv_z_bucket"]).agg(mean_5d_ret=(C.TARGET_RETURN_COL, lambda s: 100 * (s.mean() - 1)),
                                         share_up=("ret_up", "mean"), n=("ret_up", "size"))
g
'''),
        code('''
# FII index-futures flows vs next-week NIFTY returns
mk = feats.groupby("Date").agg(fii=("fii_idx_fut_net_cr_z60", "first"), ret=(C.TARGET_RETURN_COL, "mean")).dropna()
mk["fii_bucket"] = pd.qcut(mk.fii, 5, labels=["strong sell", "sell", "neutral", "buy", "strong buy"])
mk.groupby("fii_bucket", observed=True).ret.agg(lambda s: 100 * (s.mean() - 1)).plot.bar(
    title="Avg 5-day stock return (%) by FII index-futures flow z-score");
'''),
        code('''
for col in ["indiavix_regime", "trend_regime", "rsi_bin", "dist_52w_low_bin"]:
    display(feats.groupby(col, observed=True)[C.TARGET_COL].agg(["mean", "size"]).round(3).T)
'''),
        md("## 3. Modelling"),
        code('''
tuning = pd.read_csv(C.MODELS_DIR / "tuning_results.csv")
tuning.sort_values(["model", "precision_top10pct"], ascending=[True, False])
'''),
        code("metrics = pd.read_csv(C.OUTPUT_DIR / 'model_metrics.csv'); metrics"),
        code('''
rf = M.load_models()["models"]["rf"]
features = json.loads((C.MODELS_DIR / "meta.json").read_text())["features"]
imp = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False).head(30)
ax = imp.sort_values().plot.barh(figsize=(8, 9), title="RandomForest feature importance (top 30)")
plt.tight_layout(); plt.savefig(IMG / "feature_importance.png", dpi=110)
imp.head(15)
'''),
        code('''
# Calibration-style check on test: realised share of up-moves by predicted-probability decile
t = pred[(pred.split == "test") & pred[C.TARGET_COL].notna()].copy()
for m in ["pred_dt", "pred_rf", "pred_mlp", "pred_ens"]:
    t[m + "_dec"] = pd.qcut(t[m].rank(method="first"), 10, labels=False)
pd.DataFrame({m: t.groupby(m + "_dec")[C.TARGET_COL].mean() for m in ["pred_dt", "pred_rf", "pred_mlp", "pred_ens"]}).round(3)
'''),
        md("## 4. Trading simulations (out-of-sample test period)"),
        code("pd.read_csv(C.OUTPUT_DIR / 'vector_simulation.csv')"),
        code('''
strat = pd.read_csv(C.OUTPUT_DIR / "strategy_metrics.csv")
best_strategy = strat.loc[strat.chosen_on_valid, "strategy"].iloc[0]
strat
'''),
        code('''
curves = pd.read_parquet(C.OUTPUT_DIR / "equity_curves.parquet").set_index("Date")
fig, ax = plt.subplots(2, 1, figsize=(13, 9))
curves.plot(ax=ax[0], title="Equity curves, INR 10 lakh start (test period)")
(curves / curves.cummax() - 1).plot(ax=ax[1], title="Drawdowns", legend=False)
plt.tight_layout()
# README figure: chosen strategy vs benchmark only
fig2, ax2 = plt.subplots(figsize=(10, 4))
sel = [c for c in curves.columns if c == best_strategy or c.startswith("NIFTY")]
curves[sel].plot(ax=ax2, title=f"Out-of-sample 2025-26: {best_strategy} vs NIFTY 50 (INR 10 lakh start)")
fig2.tight_layout(); fig2.savefig(IMG / "equity_test.png", dpi=110)
'''),
        code('''
roll = curves.pct_change(63).dropna()
roll.plot(figsize=(13, 4), title="Rolling 3-month returns"); plt.axhline(0, c="k", lw=.5);
'''),
        md("## 5. Deep analysis"),
        code('''
trades = pd.read_parquet(C.OUTPUT_DIR / "trades.parquet")
best = strat.loc[strat.chosen_on_valid, "strategy"].iloc[0]
best_model = P._strategy_model(best)
print("strategy chosen on the valid period:", best, "| model:", best_model)
tb = trades[trades.strategy == best].copy()
tb["Symbol"] = tb.ticker.str.removesuffix(".NS")
tb.groupby("Symbol").agg(trades=("pnl", "size"), win_rate=("pnl", lambda s: (s > 0).mean()),
                         avg_ret=("return_%", "mean"), pnl=("pnl", "sum")).sort_values("pnl").round(2)
'''),
        code('''
# Precision of the chosen model's rule on test by industry, month and market regime
rule = f"pred_{best_model}_rule"
t = pred[(pred.split == "test") & (pred[rule] == 1) & pred[C.TARGET_COL].notna()].copy()
t["month"] = t.Date.dt.month_name()
t["regime"] = np.where(t.nifty50_close_to_sma200 > 1, "bull", "bear")
t["vix"] = pd.cut(t.indiavix_level, [0, 13, 17, 22, 100], labels=["calm", "normal", "elevated", "panic"])
for col in ["industry", "month", "regime", "vix"]:
    display(t.groupby(col, observed=True)[C.TARGET_COL].agg(precision="mean", signals="size").round(3).sort_values("signals", ascending=False).T)
'''),
        code('''
# Debug wrong predictions: the most confident signals that lost the most
wrong = pred[(pred.split == "test") & (pred[rule] == 1) & (pred[C.TARGET_COL] == 0)]
cols = ["Date", "Symbol", f"pred_{best_model}", "growth_future_5d", "deliv_pct", "indiavix_level", "nifty50_close_to_sma200", "dist_52w_low", "volatility_20d"]
display(wrong.nsmallest(15, "growth_future_5d")[cols])
right = pred[(pred.split == "test") & (pred[rule] == 1) & (pred[C.TARGET_COL] == 1)]
pd.DataFrame({"wrong": wrong[cols[4:]].median(), "right": right[cols[4:]].median()})
'''),
        code('''
# Why the signal precision does not translate into portfolio returns: signals cluster by day
sig = pred[(pred.split == "test")].groupby("Date")[rule].sum()
print(f"test days: {len(sig)}, days with >=1 signal: {(sig > 0).mean():.1%}, "
      f"median signals on signal days: {sig[sig > 0].median():.0f}, max: {sig.max():.0f}")
print(f"capacity: max {C.MAX_POSITIONS} positions, {C.MAX_NEW_PER_DAY} new per day -> share of signals that can be taken "
      f"on signal days: {(np.minimum(sig[sig > 0], C.MAX_NEW_PER_DAY).sum() / sig.sum()):.1%}")
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
sig.plot(ax=ax[0], title=f"{rule}: signals per day (test)")
t = pred[(pred.split == "test") & (pred[rule] == 1) & pred[C.TARGET_COL].notna()].copy()
t["day_signals"] = t.Date.map(sig)
t["bucket"] = pd.cut(t.day_signals, [0, 2, 5, 10, 20, 100])
t.groupby("bucket", observed=True)[C.TARGET_RETURN_COL].agg(lambda x: 100 * (x.mean() - 1)).plot.bar(
    ax=ax[1], title="avg 5-day return (%) of a signal vs number of signals that day"); plt.tight_layout()
'''),
        md("""
## 6. Findings and ideas

The cell below prints the key numbers from this run; the written discussion lives in the README
(it is updated after each full re-run).

Ideas for improvement:
* **Universe**: today's NIFTY 100 constituents are used for the whole history (survivorship bias);
  the dataset's point-in-time liquidity universe (`universe/nse_liquid.parquet`) removes it.
* **Features**: participant-wise open interest (client / DII / FII / Pro long-short) from the NSE
  archives, block and bulk deals, results calendar (earnings weeks), sector-relative delivery.
* **Models**: rank/regression objectives (predict excess return) instead of a 0/1 target;
  sequence models (LSTM/Transformer) over the last 60 days per stock; walk-forward retraining.
* **Strategy**: long-short with NIFTY futures as the hedge, volatility-targeted position sizing,
  avoid entries on high India VIX days.
"""),
        code('''
print(strat[["period", "strategy", "CAGR_%", "sharpe", "max_drawdown_%", "trades", "win_rate_%", "chosen_on_valid"]].to_string(index=False))
print(metrics[metrics.split == "test"].to_string(index=False))
'''),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


if __name__ == "__main__":
    NB_DIR.mkdir(exist_ok=True)
    nbf.write(end_to_end(), NB_DIR / "00_end_to_end_workflow.ipynb")
    nbf.write(research(), NB_DIR / "01_research.ipynb")
    print("notebooks written to", NB_DIR)
