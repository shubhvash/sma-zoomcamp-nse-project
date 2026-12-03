# NIFTY 100 weekly ML trading with NSE delivery and FII flow data

Final project for the [Stock Markets Analytics Zoomcamp](https://github.com/DataTalksClub/stock-markets-analytics-zoomcamp) (2026 cohort).

An end-to-end system for **Indian large caps (NIFTY 100, National Stock Exchange)**. It predicts
whether each stock will rise over the **next week (5 trading days)**, turns the predictions into
long-only trading strategies, backtests them honestly, and runs daily as an automated pipeline with an
API and a dashboard.

| | |
|---|---|
| Market | NSE India, NIFTY 100 constituents (NIFTY 50 + Next 50), daily bars, 2014 onward |
| Target | `is_positive_growth_5d_future`: buy at the **next day's open**, sell at the close 5 trading days later; 1 if positive |
| New data sources | **Hugging Face [`tejhq/indian-markets`](https://huggingface.co/datasets/tejhq/indian-markets)**: official NSE bhavcopy prices + **NSE delivery data for every NSE equity** (5.06M rows since 2015); **NSE FII derivatives statistics** archive (foreign institutional flows/open interest, daily since 2015) |
| Models | DecisionTree, RandomForest (scikit-learn), MLP (**PyTorch**), ensemble |
| Model result (test, 2025-01 to 2026-12) | RandomForest rule: **61.1% precision on 3,798 signals** vs a 49.6% base rate, +1.17% net per 5-day trade |
| Portfolio result (test) | Strategy chosen on valid (RF + probability sizing + 5% stop): **+5.0% CAGR, max drawdown -9.1%** vs NIFTY 50 +4.2% CAGR, max drawdown -15.6%. Sharpe -0.13 vs -0.10 (6.5% risk-free rate). **It does not clearly beat the benchmark.** §5 explains why. |
| Stack | uv, pandas, TA-Lib, scikit-learn, PyTorch, FastAPI, Streamlit, Docker, cron |

![Out-of-sample equity](docs/img/equity_test.png)

---

## Contents

1. [Problem description](#1-problem-description)
2. [Data sources and features](#2-data-sources-and-features)
3. [Transformations and EDA](#3-transformations-and-eda)
4. [Modelling](#4-modelling)
5. [Trading simulation](#5-trading-simulation)
6. [Automation: how to run it](#6-automation-how-to-run-it)
7. [Repository layout](#7-repository-layout)
8. [Limitations and ideas](#8-limitations-and-ideas)
9. [Evaluation checklist](#9-evaluation-checklist)

---

## 1. Problem description

**Question.** Using everything known after the NSE close on day *t*, which NIFTY 100 stocks are likely
to go up over the following week, and can a simple portfolio that buys them beat simply holding
the index?

**Why India / NSE.** The course lectures cover US large caps with Yahoo Finance and FRED data. The
Indian market publishes two daily datasets that the US market does not, and that are believed to carry
information about the "quality" of buying:

* **Delivery %:** the share of traded volume that is actually delivered (settled into demat accounts),
  as opposed to intraday churn. Indian traders read a rising delivery % as genuine accumulation.
* **FII derivatives positions:** what foreign institutional investors bought and sold, and how much
  open interest they hold in index/stock futures and options, every day.

**How the solution is used.** Every trading evening, after the data for the day is published (~19:00-22:00 IST),
a cron job updates all data incrementally, recomputes features and model probabilities, and writes the
list of stocks to **buy at the next open**. The FastAPI backend serves the signals, model metrics,
backtests and trades, and the Streamlit dashboard shows them. The backtest uses the same rules: buy at
the next open, hold 5 trading days, at most 10 positions, all capital reinvested, 0.15% cost per side.

**Honest evaluation protocol.** Time-based split with a 1-week embargo between splits:

| split | dates | used for |
|---|---|---|
| train | 2015-06 to 2022-12 | fitting models |
| valid | 2023-01 to 2024-12 | hyper-parameters, decision thresholds, **choosing the strategy** |
| test | 2025-01 to 2026-12 | reporting only, never used for any choice |

After tuning, models are refit on train+valid and predict the test period. Valid-period metrics and
simulations use the predictions of the **train-only** models, so they are out-of-sample too.

> **Disclosure.** After the first test run of this version, two simulation settings were changed:
> position capacity was raised from 5 to 10 (the universe doubled from 50 to 100 stocks), and the
> strategy selection now requires at least 50 valid-period trades. The first pick had 25 valid trades,
> too few for a meaningful Sharpe. Both rules are justified without the test period. The test numbers
> are reported as they came out, including the bad ones.

## 2. Data sources and features

| # | Source | What | Rows (raw) | Code |
|---|---|---|---|---|
| 1 | **Hugging Face `tejhq/indian-markets`, new** | `prices_adjusted/nse_YYYY.parquet`: official NSE bhavcopy OHLCV + back-adjusted close (splits, bonuses, dividends) for the 100 stocks since 2014; renames followed via ISIN (`symbol_history`) | 284k | `hf.stock_prices` |
| 2 | **Hugging Face `tejhq/indian-markets`, new** | `delivery/nse`: traded qty, deliverable qty, delivery % for **all** NSE equities (EQ series), daily since 2015 | **5,057,293** | `hf.delivery` |
| 3 | **NSE archive, new** | `fii_stats_dd-Mon-yyyy.xls`: FII buy/sell contracts and value, open interest for index futures, index options, stock futures, stock options, daily since 2015 | 2,952 days x 24 values | `data._parse_fii` |
| 4 | Yahoo Finance (lectures) | 19 NSE indices: NIFTY 50, Bank, India VIX, Next 50, NIFTY 100/500, 13 sector/thematic indices; plus S&P 500, VIX, USD/INR, Brent, gold | 77k | `data.update_yahoo` |
| 5 | FRED (lectures) | US 10Y and 2Y yields, Fed funds, India 10Y government bond yield | 5k | `data.update_fred` |
| 6 | niftyindices.com | current NIFTY 100 constituents + industry | 100 | `data.load_universe` |

**Hugging Face dataset.** It is a public, key-free mirror of NSE's daily bhavcopy and delivery files,
updated every trading evening. Its licence is *free for personal and research use; check NSE/BSE terms
before redistribution*. This repo therefore **does not redistribute any data**: everyone downloads
it from Hugging Face with the pipeline. The data was checked against Yahoo (RELIANCE close on
2026-12-02: 1349.1 on both) and its split handling against TATASTEEL's 1:10 split (July 2022).

**FII archive.** Scraped politely from `nsearchives.nseindia.com` (~2,950 files, 4 workers). Each day is
cached, and holidays or unpublished days are remembered.

### Feature sets (combined table: 257,441 rows x 298 columns, 437 model inputs after dummies)

| Set | # | Content |
|---|---|---|
| `GROWTH` | 8 | `growth_{1,3,5,10,21,63,126,252}d` (as in lectures) |
| `TECH_INDICATORS` | 42 | TA-Lib momentum/volume/volatility/cycle indicators (ADX, MACD, RSI, STOCH, MFI, ATR, OBV, Hilbert transform, ...) |
| `TECH_PATTERNS` | 61 | all TA-Lib candlestick patterns (`cdl*`) |
| `CUSTOM_NUMERICAL` | 16 | volatility 20/60d, close vs SMA 10/20/50/200, 52-week high/low distance, gap, volume ratio, relative strength vs NIFTY, cross-sectional rank |
| `DELIVERY` **(new)** | 15 | see below |
| `FII` **(new)** | 22 | see below |
| `SECTOR` **(new)** | 7 | see below |
| `MACRO` | 100 | growth of the 19 NSE indices and global series (1/5/21/63 days), India VIX, VIX, yields, US yield curve, India-US yield spread, NIFTY trend and volatility |
| `CATEGORICAL` -> dummies | 11 sets | Month, Weekday, Ticker, industry + 7 binned features (below) |

**New delivery features (15).**
* Per stock: `deliv_pct` (delivery %), `deliv_qty`, `deliv_qty_ln`, `deliv_pct_ma5` / `deliv_pct_ma20`
  (5/20-day averages), `deliv_pct_ma5_to_ma20` (short vs long delivery trend), `deliv_pct_z60` (z-score
  vs the stock's own 60-day history), `deliv_pct_chg5` (5-day change), `deliv_qty_ratio20` (delivered
  qty vs 20-day average), `traded_qty_ratio20`, `deliv_pct_cs_rank` (delivery % rank among universe
  stocks that day).
* Market-wide, computed over **all ~1,500-2,000 NSE equities**: `mkt_deliv_pct_median`,
  `mkt_deliv_ratio` (total delivered / total traded), `mkt_deliv_ratio_z60`, `mkt_deliv_breadth` (share
  of stocks whose delivery % is above their 20-day average), `mkt_traded_qty_ratio20` (market volume vs
  its 20-day average).

**New FII features (22).**
* For each of index futures, index options, stock futures and stock options: `*_buy_sell_ratio`
  (contracts bought / sold), `*_net_contracts_to_oi` (net flow relative to open interest), and
  `*_oi_chg1` / `*_oi_chg5` (1-day and 5-day open-interest change).
* For index and stock futures, money flows in INR crore as well: `*_net_cr`, `*_net_cr_5d` (weekly
  sum) and `*_net_cr_z60` (z-score).

**New sector features (7).** Each stock is mapped from its niftyindices industry to its NSE sector index
(IT, Pharma, Auto, Metal, FMCG, Realty, Financial Services, Energy, Infrastructure, Consumption; NIFTY 500
otherwise):
* `sector_growth_{5,21,63}d`: the sector's own momentum.
* `rel_sector_{5,21,63}d`: the stock vs its sector.
* `sector_cs_rank_21d`: the stock's rank within its sector.

**Timing rules (no look-ahead).** NSE files for day *t* are published the evening of *t*. US and global
series close after NSE, so they are **lagged one day**. Monthly FRED data is lagged one month. The
target enters at the **next open**, not the close at which the signal is computed.

## 3. Transformations and EDA

`features.build_features()` joins all sources into **one dataframe** keyed by (Date, Ticker).
Delivery rows are joined on the symbol a stock had *on that day*, so renames such as ZOMATO -> ETERNAL
keep their history. `features.feature_sets()` defines the named sets (`GROWTH`, `TECH_INDICATORS`,
`TECH_PATTERNS`, `CUSTOM_NUMERICAL`, `DELIVERY`, `FII`, `SECTOR`, `MACRO`, `CATEGORICAL`, `TO_PREDICT`).

**Transformed (binned/derived) features, each one dummy set:**
* `rsi_bin` (oversold..overbought)
* `indiavix_regime` (calm / normal / elevated / panic)
* `deliv_pct_bin`
* `dist_52w_low_bin`
* `growth_252d_bin`
* `fii_idx_fut_net_sign` (FII buying or selling index futures over the last week)
* `trend_regime` (NIFTY above or below its 200-day average)

The ratios and z-scores listed above are also derived features.

EDA lives in [`notebooks/01_research.ipynb`](notebooks/01_research.ipynb). Findings:

* **Target:** the share of positive 5-day returns is 50.8% in train, 53.8% in valid and 49.6% in the
  2025-26 test period (a sideways NIFTY). Accuracy on its own is therefore meaningless, so precision
  and AUC are what count.
* **Regimes:** the share of up-weeks is *higher* after panic India VIX readings (55.0%) and in bear
  trends (52.5%) than in calm (50.1%) or bull (50.6%) markets. This is mean reversion after sell-offs.
* **Delivery %:** sorting stock-days by delivery z-score, the share of up-weeks rises only from 50.7%
  (bottom decile) to 51.3% (top), and mean returns are not monotonic. Univariately it is a weak signal.
* **Correlations:** the strongest Spearman correlations with the 5-day forward return come from the
  **new NSE sources** and volatility:

  | feature | Spearman correlation |
  |---|---|
  | FII stock-option open-interest change over 5 days | -0.048 |
  | NIFTY Energy 5-day return | -0.043 |
  | India VIX | +0.042 |
  | FII stock-futures buy/sell ratio | +0.039 |
  | FII stock-futures net flow | +0.038 |
  | Market-wide delivery breadth | -0.032 |

  Short-term index reversal follows. All correlations are small, as expected for weekly returns. The
  sector features are weaker (max |rho| 0.019).

## 4. Modelling

`models.tune_and_train()` tunes each model on train and scores it on valid. The selection metric is the
precision of each day's top-10% predictions (what a strategy actually buys), with AUC as tie-breaker. It
then picks a **decision threshold** on valid (the highest-precision threshold that still trades at least
3% of rows) and refits on train+valid.

| Model | Grid | Chosen |
|---|---|---|
| DecisionTree | depth 4/6/8/12 x min leaf 50/200 | depth 8, leaf 50, threshold 0.55 |
| RandomForest | depth 6/10/14 x min leaf 20/100, 200 trees | depth 10, leaf 100, threshold 0.57 |
| PyTorch MLP | (256,64) or (128,) x dropout 0.2/0.5; BatchNorm, AdamW, early stopping on AUC; robust scaling | (256,64), dropout 0.2, threshold 0.45 |
| Ensemble | mean probability of the three | threshold 0.59 |

Out-of-sample metrics (`data/outputs/model_metrics.csv`):

| model | split | AUC | precision at threshold | share of rows traded | precision of daily top 10% | base rate |
|---|---|---|---|---|---|---|
| DecisionTree | valid | 0.532 | 0.566 | 34.0% | 0.482 | 0.538 |
| DecisionTree | test | 0.510 | 0.506 | 31.1% | 0.468 | 0.496 |
| **RandomForest** | valid | **0.545** | **0.619** | 5.2% | **0.550** | 0.538 |
| **RandomForest** | test | 0.530 | **0.611** | 8.2% | 0.505 | 0.496 |
| PyTorch MLP | valid | 0.491 | 0.526 | 39.1% | 0.533 | 0.538 |
| PyTorch MLP | test | **0.548** | 0.526 | 51.4% | 0.524 | 0.496 |
| Ensemble | valid | 0.507 | 0.551 | 15.1% | 0.539 | 0.538 |
| Ensemble | test | 0.541 | 0.562 | 21.7% | 0.524 | 0.496 |

**Custom decision rules:** each model only trades when its probability exceeds the threshold chosen on
valid. This lifts RandomForest precision on test from the 49.6% base rate to **61.1%**. On test, the top
probability decile has 59.3% (RF), 60.1% (MLP) and 61.9% (ensemble) up-weeks vs 49.6% overall.

**Findings.**
* RandomForest is the most robust model on valid and has the best rule precision on test. The single
  tree barely beats chance on test. The MLP ranks poorly on valid (AUC < 0.5) but well on test. That
  instability is the reason it was not selected.
* RandomForest importance is dominated by **market-level** features: US yield curve, NIFTY Next 50 /
  PSE / Pharma / Energy momentum, FII stock-option open-interest changes, Brent, USD/INR and the
  India-US yield spread (`docs/img/feature_importance.png`). The model learns **when** to be long much
  more than **which** stock to buy (see §5).
* The averaged ensemble is worse than RandomForest alone on valid: the members' probabilities are
  calibrated differently, so a mean of raw probabilities dilutes the RF signal.

## 5. Trading simulation

Code in `src/sma_nse/simulate.py`, results in `data/outputs/`.

**Vector simulations** (`sim1_` ... `sim7_` columns) put INR 10,000 on every signal, hold it for 5 days
and pay costs. They cover each model's rule, the ensemble's top-1 and top-3 per day, and the ensemble
rule in bull markets only. The RandomForest rule makes **+1.05% (valid) and +1.17% (test) net per
trade**. These simulations assume unlimited capital, so every signal is taken.

**Exact simulations** run a day-by-day loop with:
* a cash account and reinvestment of gains
* at most 10 concurrent positions and 4 new positions a day
* entry at the next open; exit at the close after 5 days, or on a stop-loss / take-profit touched by the daily low/high
* 0.15% cost per side

11 strategies are simulated:

| | strategy | advanced features |
|---|---|---|
| S1-S3 | ensemble basic / +stop 5% & take-profit 8% / +probability-weighted sizing | risk management, sizing |
| S4 | ensemble, bull regime only (NIFTY > 200-day average) | market-condition filter |
| S5 | ensemble, max 3 positions, 1 new a day | concentrated |
| S6 | RandomForest basic | |
| S7 | MLP basic | |
| S8-S11 | RandomForest + stop/take-profit, + probability sizing, + India VIX < 22 filter, + bull regime | risk management, sizing, regime filters |

**Selection on valid:** the best valid Sharpe among strategies with at least 50 valid trades is **S9**
(RandomForest + probability sizing + 5% stop). On valid it made +6.1% CAGR, Sharpe -0.05, max drawdown
-4.3%. NIFTY made +14.0%, Sharpe 0.64, drawdown -10.9%. **No strategy beat NIFTY on valid.**

**Test period (out-of-sample, 2025-01-01 to 2026-12-02):**

| strategy | CAGR % | Sharpe | Sortino | max DD % | trades | win rate % |
|---|---|---|---|---|---|---|
| **S9 RF + prob. sizing + stop (chosen on valid)** | **5.04** | -0.13 | -0.08 | **-9.12** | 129 | 49.6 |
| S6 RF basic | 6.20 | 0.01 | 0.01 | -12.75 | 119 | 53.8 |
| S8 RF + stop 5% / TP 8% | 2.60 | -0.41 | -0.26 | -10.99 | 134 | 50.0 |
| S10 RF + no-panic-VIX + stop | 2.38 | -0.53 | -0.29 | -8.48 | 102 | 49.0 |
| S1 ensemble basic | 11.05 | 0.36 | 0.45 | -17.96 | 634 | 48.4 |
| S3 ensemble + prob. sizing + stop | 8.30 | 0.18 | 0.23 | -15.90 | 665 | 47.8 |
| S7 MLP | 3.63 | -0.08 | -0.11 | -19.19 | 935 | 48.7 |
| S5 ensemble concentrated | -1.43 | -0.41 | -0.59 | -17.10 | 209 | 47.8 |
| **NIFTY 50 buy & hold** | **4.16** | -0.10 | -0.16 | **-15.56** | | |

(Sharpe/Sortino use a 6.5% risk-free rate, the Indian T-bill yield. The NIFTY index excludes dividends,
about 1.3% a year.)

**Profitability discussion (honest).**
* The chosen strategy returns slightly more than NIFTY (5.0% vs 4.2% CAGR) with a much smaller drawdown
  (-9.1% vs -15.6%), but its Sharpe is below zero and slightly below the index. That is **not** a
  convincing outperformance. On valid, no strategy beat buy & hold.
* The best test result (S1 ensemble basic, 11.1% CAGR) was the 4th-best strategy on valid. Picking it
  with hindsight would be test-set selection, so it is shown only for transparency.
* An earlier version of this project (NIFTY 50 universe, Yahoo prices; still in the git history)
  reported +15.1% test CAGR with the same method. The edge changed substantially with the universe and
  data source. **This sensitivity is itself the main lesson:** a single backtest is not evidence of an edge.

**Deep analysis: why 61% signal precision does not become portfolio returns** (research notebook, section 5):
* **The signals are market timing, not stock picking.** 3,789 of the 3,798 RF test signals fire while
  NIFTY is *below* its 200-day average. They fire on only **9.5% of test days**, and on those days the
  model flags a median of **96 of the 100 stocks** at once (all probabilities move together after a
  sell-off).
* **Capacity:** with 10 positions and 4 new per day, the portfolio can take only ~4.7% of the signals on
  a signal day, and its pick among nearly identical probabilities is close to random. The vector
  simulation's +1.17% per trade is an average over *all* 96 stocks; the portfolio gets a small sample of it.
* **Exposure:** the chosen strategy is invested on only 18.9% of test days (1.2 positions on average)
  and holds cash otherwise. Idle cash earns nothing in the backtest, so returns are understated. 31 of
  its 129 trades exited on the 5% stop, which cuts dips that recovered within the week.
* RF-rule precision on test by industry:
  * Best: Metals 73.2%, Oil & Gas 69.8%, Services 68.8%, Power 66.7%.
  * Financial Services: 62.8%, on the most signals (865).
  * Weakest: Healthcare 50.6%, IT 52.1%, Telecom 54.3%.
* By month: April 93.4% and October 85.5% (sell-offs that ended within a week) vs February 47.1% and
  March 52.4% (multi-week drawdowns in 2025 and 2026, with the most signals: 862 and 1,478).
* By India VIX: precision is 62.2% at normal levels, 61.7% after panic spikes and 56.0% when elevated.
* Wrong and right signals have almost identical medians for delivery %, VIX, trend, volatility and
  distance from the 52-week low. Single features don't separate the losers. The natural fix is a
  **cross-sectional target** (see §8).

## 6. Automation: how to run it

### Install (uv, Python 3.12)

```bash
git clone https://github.com/shubhvash/sma-zoomcamp-nse-project.git
cd sma-zoomcamp-nse-project
curl -LsSf https://astral.sh/uv/install.sh | sh     # if uv is missing
uv sync                                             # creates .venv from uv.lock (TA-Lib and PyTorch wheels included)
```

No API keys are needed: Hugging Face, Yahoo, FRED and the NSE archive are all public.

### Two regimes

```bash
# A) download regime: fetch or incrementally update ALL data, then train, predict, simulate
#    first run ~20 min (300 MB from Hugging Face in ~1 min, ~2,950 NSE FII files, training ~6 min)
uv run sma-nse --regime download

# B) file regime: no downloads, use the parquet files already in data/raw
uv run sma-nse --regime file

# useful flags
uv run sma-nse --regime download --no-train          # daily inference with saved models (~1-2 min)
uv run sma-nse --regime file --no-rebuild-features   # reuse data/processed/features.parquet
uv run sma-nse --regime file --skip-sim
```

**Incremental loading.**
* **Hugging Face:** the dataset's file list carries a content hash per file. A local manifest
  (`data/cache/hf/manifest.json`) stores the hashes already downloaded, and only new or changed files
  are fetched. Daily that is the current-year price and delivery files (~26 MB). A re-run with no
  new data downloads nothing: `[hf] 0 file(s) downloaded, 27 unchanged`.
* **Yahoo:** tables are extended from the last stored date. A full ticker history is re-downloaded only
  when a dividend or split changes adjusted prices.
* **NSE FII:** only trading days missing from the stored table are downloaded.
* **FRED:** re-downloaded each run (small), falling back to the stored copy.

**Storage.** Data lives in `data/` (git-ignored) or in any folder set by `SMA_NSE_DATA_DIR`, e.g. a
mounted Google Drive. A private backup for your own machines can be made with
`uv run python -m sma_nse.snapshot make` and restored with `... snapshot fetch <your private link>`.
It is not published here because of the data licence.

### Daily cron job

```bash
crontab -e
# weekdays 22:30 IST (after the Hugging Face update): new data + predictions with saved models; Saturday: retrain
30 22 * * 1-5 /path/to/sma-zoomcamp-nse-project/scripts/run_daily.sh
0  10 * * 6   /path/to/sma-zoomcamp-nse-project/scripts/run_daily.sh --retrain
```

Logs go to `data/logs/`. The latest trades are in `data/outputs/latest_signals.csv` and at `GET /signals/latest`.

### API (FastAPI) and dashboard (Streamlit)

```bash
uv run uvicorn api.main:app --port 8000          # docs at http://localhost:8000/docs
uv run streamlit run app/dashboard.py            # http://localhost:8501
```

Endpoints:
* `/health`, `/signals/latest`, `/predictions?symbol=INFY&days=30&top=5`
* `/metrics/models`, `/metrics/strategies`, `/metrics/vector`
* `/equity`, `/trades?strategy=S9_rf_prob_sizing_stop`
* `POST /refresh?retrain=false` (runs the pipeline in the background)

The dashboard has tabs for latest signals, backtests (valid/test), model metrics, trades per strategy
and per-stock prediction history, plus a refresh button.

### Docker

```bash
docker compose run --rm pipeline        # one-off full pipeline into ./data
docker compose up api dashboard         # API on :8000, dashboard on :8501
```

### Notebooks (local or Colab)

* [`notebooks/00_end_to_end_workflow.ipynb`](notebooks/00_end_to_end_workflow.ipynb): calls the
  package functions step by step: data, features, models, predictions, simulations, latest trades.
  [Open in Colab](https://colab.research.google.com/github/shubhvash/sma-zoomcamp-nse-project/blob/main/notebooks/00_end_to_end_workflow.ipynb)
* [`notebooks/01_research.ipynb`](notebooks/01_research.ipynb): EDA, tuning, importance, simulations,
  deep analysis. [Open in Colab](https://colab.research.google.com/github/shubhvash/sma-zoomcamp-nse-project/blob/main/notebooks/01_research.ipynb)

The first cell of each notebook clones the repo and installs it when run in Colab. Locally, run
`uv run jupyter lab`. The notebooks are generated by `scripts/build_notebooks.py` and executed with
`uv run jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb`.

## 7. Repository layout

```
src/sma_nse/
  config.py      paths, dates, universe, index lists, costs (single place for settings)
  hf.py          Hugging Face dataset: incremental sync, stock prices (ISIN-aware), delivery
  data.py        Yahoo / FRED / NSE FII ingestion, universe, DataRepository
  features.py    one combined table, TA-Lib, delivery, FII, sector, macro, binned features, feature sets
  models.py      DecisionTree, RandomForest, PyTorch MLP, tuning, thresholds, persistence
  simulate.py    vector + exact simulations, metrics, benchmark
  pipeline.py    end-to-end workflow + CLI (`uv run sma-nse`)
  snapshot.py    private data backup for the file regime
api/main.py      FastAPI backend
app/dashboard.py Streamlit dashboard
scripts/         run_daily.sh (cron), build_notebooks.py
notebooks/       00_end_to_end_workflow.ipynb, 01_research.ipynb
docs/img/        figures used in this README
Dockerfile, docker-compose.yml, pyproject.toml, uv.lock
```

## 8. Limitations and ideas

* **Cross-sectional target (most promising):** the model times the market, but the portfolio needs to
  pick stocks. Predict *excess* return over NIFTY (already computed: `growth_future_5d_excess`) or use
  a ranking objective. Then the 10 slots go to the best stocks rather than a random 10 of 96. A NIFTY
  futures hedge would turn the market-timing signal into its own overlay.
* **Survivorship bias:** today's NIFTY 100 list is used for the whole history. The Hugging Face
  dataset's point-in-time liquidity universe (`universe/nse_liquid.parquet`) removes it.
* **Robustness:** results changed a lot between universes. Walk-forward retraining (yearly) and
  several test windows would show how stable any edge is.
* **Features:** NSE participant-wise open interest (client / DII / FII / proprietary long-short), bulk
  and block deals, earnings-week flags, sector-relative delivery.
* **Models:** calibrated probabilities before ensembling (rank average); sequence models
  (LSTM/Transformer) on the last 60 days per stock.
* **Execution realism:** idle cash earns nothing (understates returns); no slippage beyond the
  0.15%-per-side cost; the stop-loss assumes fills at the stop price.

## 9. Evaluation checklist

| Criterion | Where |
|---|---|
| Problem described with context, end goal and usage; new problem (NSE India, weekly) | §1 |
| Lecture data sources + features | Yahoo, FRED, TA-Lib, growth features (§2) |
| 20+ new features with descriptions | 15 delivery + 22 FII + 7 sector features (§2) |
| New data source (not YFinance/FRED) | Hugging Face NSE dataset (prices, delivery) + NSE FII archive (§2) |
| > 1M records | NSE delivery table: 5,057,293 rows |
| One combined dataframe; feature sets defined | `features.build_features`, `feature_sets` (§3) |
| 5+ new transformed features | 7 binned dummy sets + ratios/z-scores (§3) |
| EDA, correlation with target | research notebook §2, §3 above |
| DecisionTree, RandomForest + more than one model | §4 |
| Custom decision rules | thresholds chosen on valid (§4) |
| Hyper-parameter tuning | `MODEL_GRIDS`, `tuning_results.csv` (§4) |
| New model: deep neural network (PyTorch MLP) | `models.TorchMLPClassifier` |
| Vector simulations, 2+ strategies (`sim1_`...`sim7_`) | §5 |
| Exact simulation with reinvestment | `simulate.exact_simulation` |
| CAGR, Sharpe, Sortino, max drawdown, rolling returns vs benchmark | §5, research notebook |
| Advanced: stop-loss, take-profit, probability sizing, regime filters, max concurrent positions | S2-S5, S8-S11 |
| Exceptional profitability vs benchmark | **Not achieved** out of sample. §5 explains why. |
| Deep analysis by industry / month / regime / signal clustering, wrong predictions | §5, research notebook §5 |
| Scripts + one notebook running the end-to-end workflow | `src/sma_nse/`, `00_end_to_end_workflow.ipynb` |
| Dependencies managed | `pyproject.toml` + `uv.lock` |
| Cron re-run on the latest data | `scripts/run_daily.sh` |
| Two regimes (file / download) | `--regime file|download` (§6) |
| Incremental loading, storage outside GitHub | `hf.sync` (content hashes), `data.update_*` (§6) |
| Bonus: modular, commented code | `src/sma_nse/` |
| Bonus: monitoring dashboard | FastAPI + Streamlit |
| Bonus: containerisation | Dockerfile + docker-compose |
