# NIFTY-50 weekly ML trading with NSE delivery and FII flow data

Final project for the [Stock Markets Analytics Zoomcamp](https://github.com/DataTalksClub/stock-markets-analytics-zoomcamp) (2026 cohort).

An end-to-end system for **Indian large caps (NIFTY 50, National Stock Exchange)** that predicts
whether each stock will rise over the **next week (5 trading days)**, turns the predictions into
a long-only trading strategy, backtests it honestly, and runs daily as an automated pipeline with an
API and a dashboard.

| | |
|---|---|
| Market | NSE India, NIFTY 50 constituents (50 stocks), daily bars |
| Target | `is_positive_growth_5d_future`: buy at the **next day's open**, sell at the close 5 trading days later; 1 if positive |
| New data sources | **NSE security-wise delivery archive** (5.0M rows, every NSE equity since 2015), **NSE FII derivatives statistics** (foreign institutional flows/open interest, daily since 2015) |
| Models | DecisionTree, RandomForest (scikit-learn), MLP (**PyTorch**), ensemble |
| Best strategy (chosen on 2023-24 only) | RandomForest signals, max 5 positions, 5-day hold |
| Out-of-sample result (Jan 2025 to Dec 2026) | **+15.1% CAGR, Sharpe 0.76, max drawdown -7.7%** vs NIFTY 50 buy & hold +4.2% CAGR, Sharpe -0.10, max drawdown -15.6% (after 0.30% round-trip costs) |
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

**Question.** Using everything known after the NSE close on day *t*, which NIFTY 50 stocks are likely
to go up over the following week, and can a simple portfolio that buys them beat simply holding
the index?

**Why India / NSE.** The course lectures cover US large caps with Yahoo Finance and FRED data. The
Indian market publishes two daily datasets that the US market does not, and that are believed to carry
information about the "quality" of buying:

* **Delivery %:** the share of traded volume that is actually delivered (settled into demat accounts),
  as opposed to intraday churn. A rising delivery % is read by Indian traders as genuine accumulation.
* **FII derivatives positions:** what foreign institutional investors bought and sold, and how much
  open interest they hold in index/stock futures and options, every day.

**How the solution is used.** Every trading evening (after NSE publishes its files, ~18:30 IST) a cron
job updates all data incrementally, recomputes features and model probabilities, and writes the list of
stocks to **buy at the next open**. The FastAPI backend serves the signals, model metrics, backtests and
trades, and the Streamlit dashboard shows them. The backtest uses the same rules: buy at the next open,
hold 5 trading days, at most 5 positions, all capital reinvested, 0.15% cost per side.

**Honest evaluation protocol.** Time-based split with a 1-week embargo between splits:

| split | dates | used for |
|---|---|---|
| train | 2015-06 to 2022-12 | fitting models |
| valid | 2023-01 to 2024-12 | hyper-parameters, decision thresholds, **choosing the strategy** |
| test | 2025-01 to 2026-12 | reporting only, never used for any choice |

After tuning, models are refit on train+valid and predict the test period. Valid-period metrics and
simulations use the predictions of the **train-only** models, so they are out-of-sample too.

## 2. Data sources and features

| # | Source | What | Rows (raw) | Code |
|---|---|---|---|---|
| 1 | Yahoo Finance (lectures) | OHLCV of the 50 NIFTY stocks since 2013 | 161k | `data.update_yahoo` |
| 2 | Yahoo Finance (lectures) | NIFTY 50, NIFTY Bank, India VIX, S&P 500, VIX, USD/INR, Brent, gold | 28k | `data.update_yahoo` |
| 3 | FRED (lectures) | US 10Y and 2Y yields, Fed funds, India 10Y government bond yield | 5k | `data.update_fred` |
| 4 | **NSE archive, new** | `MTO_ddmmyyyy.DAT`: traded qty, deliverable qty, delivery % for **all** NSE equities, daily since 2015 | **5,024,232** | `data._parse_delivery` |
| 5 | **NSE archive, new** | `fii_stats_dd-Mon-yyyy.xls`: FII buy/sell contracts and value, open interest for index futures, index options, stock futures, stock options, daily since 2015 | 2.9k days x 24 values | `data._parse_fii` |
| 6 | niftyindices.com | current NIFTY 50 constituents + industry | 50 | `data.load_universe` |

Sources 4 and 5 are scraped from `nsearchives.nseindia.com` (about 2,930 files each, ~10 minutes for
the first run with 4 polite workers). Each day is cached and appended incrementally, and days that are
holidays or unpublished are remembered.

### Feature sets (combined table: 135,540 rows x 226 columns, 315 model inputs after dummies)

| Set | # | Content |
|---|---|---|
| `GROWTH` | 8 | `growth_{1,3,5,10,21,63,126,252}d` (as in lectures) |
| `TECH_INDICATORS` | 42 | TA-Lib momentum/volume/volatility/cycle indicators (ADX, MACD, RSI, STOCH, MFI, ATR, OBV, Hilbert transform, ...) |
| `TECH_PATTERNS` | 61 | all TA-Lib candlestick patterns (`cdl*`) |
| `CUSTOM_NUMERICAL` | 16 | volatility 20/60d, close vs SMA 10/20/50/200, 52-week high/low distance, gap, volume ratio, relative strength vs NIFTY, cross-sectional rank |
| `DELIVERY` **(new)** | 15 | see below |
| `FII` **(new)** | 22 | see below |
| `MACRO` | 36 | index/FX/commodity growth, India VIX, VIX, yields, US yield curve, India-US yield spread, NIFTY trend and volatility |
| `CATEGORICAL` -> dummies | 11 sets | Month, Weekday, Ticker, industry + 7 binned features (below) |

**New delivery features (15).** Per stock: `deliv_pct` (delivery %), `deliv_qty`, `deliv_qty_ln`,
`deliv_pct_ma5` / `deliv_pct_ma20` (5/20-day averages), `deliv_pct_ma5_to_ma20` (short vs long
delivery trend), `deliv_pct_z60` (z-score vs the stock's own 60-day history), `deliv_pct_chg5`
(5-day change), `deliv_qty_ratio20` (delivered qty vs 20-day average), `deliv_pct_cs_rank` (delivery
% rank among NIFTY stocks that day). Market-wide over **all ~1,500-2,000 NSE equities**:
`mkt_deliv_pct_median`, `mkt_deliv_ratio` (total delivered / total traded), `mkt_deliv_ratio_z60`,
`mkt_deliv_breadth` (share of stocks whose delivery % is above their 20-day average),
`mkt_traded_qty_ratio20` (market volume vs 20-day average).

**New FII features (22).** For each of index futures, index options, stock futures, stock options:
`*_buy_sell_ratio` (contracts bought / sold), `*_net_contracts_to_oi` (net flow relative to open interest),
`*_oi_chg1`, `*_oi_chg5` (1/5-day open-interest change). For index and stock futures also money
flows in INR crore: `*_net_cr`, `*_net_cr_5d` (weekly sum), `*_net_cr_z60` (z-score).

**Timing rules (no look-ahead).** NSE files for day *t* are published the evening of *t*. US and global
series close after NSE, so they are **lagged one day**. Monthly FRED data is lagged one month. The
target enters at the **next open**, not the close at which the signal is computed.

## 3. Transformations and EDA

`features.build_features()` joins all sources into **one dataframe** keyed by (Date, Ticker), and
`features.feature_sets()` defines the named sets (`GROWTH`, `TECH_INDICATORS`, `TECH_PATTERNS`,
`CUSTOM_NUMERICAL`, `DELIVERY`, `FII`, `MACRO`, `CATEGORICAL`, `TO_PREDICT`).

**Transformed (binned/derived) features, each one dummy set:** `rsi_bin` (oversold..overbought),
`indiavix_regime` (calm / normal / elevated / panic), `deliv_pct_bin`, `dist_52w_low_bin`,
`growth_252d_bin`, `fii_idx_fut_net_sign` (FII buying/selling index futures over the last week),
`trend_regime` (NIFTY above/below its 200-day average). Plus ratios and z-scores above.

EDA lives in [`notebooks/01_research.ipynb`](notebooks/01_research.ipynb). Findings:

* **Target:** the share of positive 5-day returns is 51.6% in train, 54.3% in valid and exactly 50.0% in
  the 2025-26 test period (a sideways NIFTY). Accuracy on its own is therefore meaningless, so precision and AUC are what count.
* **Regimes:** the share of up-weeks is *higher* after panic India VIX readings (55.7%) and in bear
  trends (53.3%) than in calm or bull markets, which is mean reversion after sell-offs.
* **Delivery %:** a high delivery z-score is associated with a slightly higher probability of an up week
  (52.5% top decile vs 51.5% bottom), but not with a higher mean return. Univariately it is a weak signal.
* **Correlations:** the strongest Spearman correlations with the 5-day forward return come from the
  **new NSE sources** and volatility: FII stock-option open-interest change over 5 days (-0.042),
  India VIX (+0.041), market-wide delivery breadth (-0.033), FII stock-futures buy/sell ratio and net
  flow (+0.030 / +0.029), plus short-term reversal (NIFTY and own 5-day return, negative). All are small,
  as expected for weekly returns.

## 4. Modelling

`models.tune_and_train()` tunes each model on train and scores it on valid. Selection metric: precision
of each day's top-10% predictions (what a strategy actually buys), AUC as tie-breaker. Then it picks a
**decision threshold** on valid (the highest-precision threshold that still trades at least 3% of rows)
and refits on train+valid.

| Model | Grid | Chosen |
|---|---|---|
| DecisionTree | depth 4/6/8/12 x min leaf 50/200 | depth 12, leaf 200, threshold 0.77 |
| RandomForest | depth 6/10/14 x min leaf 20/100, 200 trees | depth 14, leaf 100, threshold 0.55 |
| PyTorch MLP | (256,64) or (128,) x dropout 0.2/0.5; BatchNorm, AdamW, early stopping on AUC; robust scaling | (256,64), dropout 0.2, threshold 0.79 |
| Ensemble | mean probability of the three | threshold 0.67 |

Out-of-sample metrics (`data/outputs/model_metrics.csv`):

| model | split | AUC | precision at threshold | share of rows traded | precision of daily top 10% | base rate |
|---|---|---|---|---|---|---|
| DecisionTree | valid | 0.527 | 0.653 | 6.9% | 0.517 | 0.543 |
| DecisionTree | test | 0.493 | 0.484 | 4.9% | 0.507 | 0.500 |
| **RandomForest** | valid | **0.536** | 0.639 | 12.0% | **0.580** | 0.543 |
| **RandomForest** | test | **0.517** | **0.551** | 16.4% | **0.527** | 0.500 |
| PyTorch MLP | valid | 0.512 | 0.593 | 6.2% | 0.569 | 0.543 |
| PyTorch MLP | test | 0.508 | 0.544 | 14.0% | 0.505 | 0.500 |
| Ensemble | valid | 0.533 | 0.610 | 3.5% | 0.566 | 0.543 |
| Ensemble | test | 0.504 | 0.531 | 6.9% | 0.500 | 0.500 |

**Custom decision rules:** each model only trades when its probability exceeds the threshold chosen on
valid. This lifts RandomForest precision on test from the 50% base rate to **55.1%**.

**Findings.**
* RandomForest is the most robust model. The single tree overfits (test AUC < 0.5). The MLP is
  competitive in ranking on valid but does not generalise as well.
* RandomForest importance is dominated by **market-level** features (Brent and Bank-Nifty momentum,
  US yield curve, NIFTY vs 200-day average, FII stock-option open-interest changes; see
  `docs/img/feature_importance.png`). In effect the model mostly learns **when** to be long (all
  probabilities move together) more than **which** stock to buy. Its signals fire on only 23% of test days.
* The averaged ensemble is worse than RandomForest alone: the members' probabilities are calibrated
  differently, so a mean of raw probabilities dilutes the RF signal.

## 5. Trading simulation

Code in `src/sma_nse/simulate.py`, results in `data/outputs/`.

**Vector simulations** (`sim1_` ... `sim7_` columns: INR 10,000 per signal, 5-day hold, costs) for
each model's rule, ensemble top-1/top-3 per day, and the ensemble rule in bull markets only.
On test, the RandomForest rule makes +0.43% net per trade over 3,848 signals (about 20% approximate CAGR on capital).

**Exact simulations** (day-by-day loop with a cash account, reinvestment of gains, max 5 concurrent
positions, max 2 new positions a day, entry at next open, exit at close after 5 days or on stop-loss /
take-profit touched by the daily low/high, 0.15% cost per side) for 11 strategies:

| | strategy | advanced features |
|---|---|---|
| S1-S3 | ensemble basic / +stop 5% & take-profit 8% / +probability-weighted sizing | risk management, sizing |
| S4 | ensemble, bull regime only (NIFTY > 200-day average) | market-condition filter |
| S5 | ensemble, max 3 positions, 1 new a day | concentrated |
| S6 | **RandomForest basic** | |
| S7 | MLP basic | |
| S8-S11 | RandomForest + stop/take-profit, + probability sizing, + India VIX < 22 filter, + bull regime | risk management, sizing, regime filters |

**Selection:** the strategy with the best **valid-period** Sharpe is S6 (RandomForest basic). Valid
period: +23.9% CAGR, Sharpe 1.71, max drawdown -4.3%, vs NIFTY +14.0%, Sharpe 0.64, drawdown -10.9%.

**Test period (out-of-sample, 2025-01-01 to 2026-12-02):**

| strategy | CAGR % | Sharpe | Sortino | max DD % | trades | win rate % |
|---|---|---|---|---|---|---|
| **S6 RandomForest (chosen on valid)** | **15.07** | **0.76** | 0.75 | **-7.66** | 149 | 58.4 |
| S8 RF + stop 5% / TP 8% | 14.24 | 0.75 | 0.71 | -9.61 | 156 | 58.3 |
| S9 RF + prob. sizing + stop | 12.80 | 0.61 | 0.59 | -7.88 | 152 | 57.2 |
| S10 RF + no-panic-VIX + stop | 7.40 | 0.13 | 0.13 | -7.51 | 141 | 57.4 |
| S11 RF + bull regime + stop | 3.12 | -1.12 | -0.64 | -1.93 | 19 | 73.7 |
| S5 ensemble concentrated | 6.13 | 0.02 | 0.02 | -13.13 | 111 | 46.8 |
| S7 MLP | 3.84 | -0.11 | -0.15 | -19.22 | 359 | 47.9 |
| S1 ensemble basic | -2.70 | -0.86 | -0.99 | -19.79 | 183 | 43.2 |
| **NIFTY 50 buy & hold** | **4.16** | -0.10 | -0.16 | **-15.56** | | |

(Sharpe/Sortino use a 6.5% risk-free rate, the Indian T-bill yield. The NIFTY index excludes dividends,
about 1.3% a year.)

**Profitability discussion.**
* The chosen strategy beats the benchmark out of sample: 15.1% vs 4.2% CAGR, with half the drawdown and
  lower volatility (11.1% vs 13.6%). It is invested on only 45% of days (1.6 positions on average)
  and holds cash otherwise. Idle cash earns nothing in the backtest, so returns are understated.
* RandomForest variants with stops/regime filters, which looked reasonable on valid, did **not** improve
  on the basic version on valid (so they were not chosen) and also not on test. A 5% stop mostly cuts
  trades that would have recovered within the week. The bull-regime filter removes the most profitable
  trades, which are rebounds after sell-offs (see the EDA regime finding).
* Rolling 3-month returns and drawdowns are plotted in the research notebook.

**Deep analysis** (research notebook, section 5):
* **It is a buy-the-dip model:** 3,503 of the 3,848 RandomForest signals on test fire while NIFTY is
  *below* its 200-day average (precision 54.6%). The 345 signals in bull markets are more precise (60.0%)
  but rare, which is why the bull-regime filter (S11) leaves only 19 trades.
* RandomForest-rule precision on test by industry: Metals 63.8%, Consumer Services 63.1%, Capital Goods
  62.7%, Services 61.7%, IT 55.6%, Financials 53.3% (the most signals: 928), and weakest Power 48.7%,
  FMCG 49.5%, Healthcare 50.8%.
* By month: precision collapses in **March** (46.4% on 1,080 signals, the most of any month: the Feb-Mar 2025
  sell-off and March 2026), May (33.4%) and August (38.3%), and is best in April (78.6%), November
  (75.5%) and October (70.8%). Dip-buying works when the sell-off ends within a week and fails in
  multi-week drawdowns.
* By India VIX: precision is worst when VIX is *elevated* (17-22: 44.7%) and best at normal levels
  (59.7%) or after panic spikes (58.2%).
* Wrong vs right signals have almost identical medians for delivery %, VIX, trend and distance from the
  52-week low. Single features don't separate the losers, which points to the next step: sequence
  information (how long the sell-off has lasted) and an earnings calendar.

## 6. Automation: how to run it

### Install (uv, Python 3.12)

```bash
git clone https://github.com/shubhvash/sma-zoomcamp-nse-project.git
cd sma-zoomcamp-nse-project
curl -LsSf https://astral.sh/uv/install.sh | sh     # if uv is missing
uv sync                                             # creates .venv from uv.lock (TA-Lib and PyTorch wheels included)
```

### Two regimes

```bash
# A) download regime: fetch or incrementally update ALL data, then train, predict, simulate (~10-15 min first run, ~3 min after)
uv run sma-nse --regime download

# B) file regime: no downloads, use parquet files in data/raw (e.g. the Google Drive snapshot)
uv run python -m sma_nse.snapshot fetch "<google-drive-link>"   # or set SMA_NSE_SNAPSHOT_URL
uv run sma-nse --regime file

# useful flags
uv run sma-nse --regime download --no-train          # daily inference with saved models
uv run sma-nse --regime file --no-rebuild-features   # reuse data/processed/features.parquet
uv run sma-nse --regime file --skip-sim
```

Data snapshot (raw tables + models + outputs, about 77 MB): **[Google Drive link, see "Data snapshot" below]**.
Create it yourself with `uv run python -m sma_nse.snapshot make`.

**Incremental loading.** Yahoo tables are extended from the last stored date, and a full ticker history
is re-downloaded only when a dividend/split changes adjusted prices. NSE tables only download trading
days missing from the stored table. FRED is re-downloaded (small) with fallback to the stored copy.
Data lives in `data/` (git-ignored) or in any folder set by `SMA_NSE_DATA_DIR`, e.g. a mounted Google Drive.

### Daily cron job

```bash
crontab -e
# weekdays 19:30 IST: new data + predictions with saved models; Saturday: retrain
30 19 * * 1-5 /path/to/sma-zoomcamp-nse-project/scripts/run_daily.sh
0  10 * * 6   /path/to/sma-zoomcamp-nse-project/scripts/run_daily.sh --retrain
```

Logs go to `data/logs/`. The latest trades are in `data/outputs/latest_signals.csv` and at `GET /signals/latest`.

### API (FastAPI) and dashboard (Streamlit)

```bash
uv run uvicorn api.main:app --port 8000          # docs at http://localhost:8000/docs
uv run streamlit run app/dashboard.py            # http://localhost:8501
```

Endpoints: `/health`, `/signals/latest`, `/predictions?symbol=INFY&days=30&top=5`, `/metrics/models`,
`/metrics/strategies`, `/metrics/vector`, `/equity`, `/trades?strategy=S6_rf_basic`, and
`POST /refresh?retrain=false` (runs the pipeline in the background). The dashboard has tabs for latest
signals, backtests (valid/test), model metrics, trades per strategy and per-stock prediction history,
plus a refresh button.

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

The first cell of each notebook clones the repo and installs it when run in Colab. Locally:
`uv run jupyter lab`. The notebooks are generated by `scripts/build_notebooks.py` and executed with
`uv run jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb`.

## 7. Repository layout

```
src/sma_nse/
  config.py      paths, dates, universe, costs (single place for settings)
  data.py        Yahoo / FRED / NSE delivery / NSE FII ingestion, incremental, DataRepository
  features.py    one combined table, TA-Lib, delivery, FII, macro, binned features, feature sets
  models.py      DecisionTree, RandomForest, PyTorch MLP, tuning, thresholds, persistence
  simulate.py    vector + exact simulations, metrics, benchmark
  pipeline.py    end-to-end workflow + CLI (`uv run sma-nse`)
  snapshot.py    make/fetch the Google Drive data snapshot (file regime)
api/main.py      FastAPI backend
app/dashboard.py Streamlit dashboard
scripts/         run_daily.sh (cron), build_notebooks.py
notebooks/       00_end_to_end_workflow.ipynb, 01_research.ipynb
docs/img/        figures used in this README
Dockerfile, docker-compose.yml, pyproject.toml, uv.lock
```

## 8. Limitations and ideas

* **Survivorship bias:** today's NIFTY 50 list is used for the whole history. Use historical
  constituents from niftyindices.com.
* **Market timing, not stock picking:** importance and signal timing show the model mostly times the
  market. Next: predict *excess* return over NIFTY (already computed: `growth_future_5d_excess`) or use a
  ranking objective, and hedge with NIFTY futures for a long-short book.
* **Features:** NSE participant-wise open interest (client / DII / FII / proprietary long-short), bulk and
  block deals, earnings-week flags, sector-relative delivery.
* **Models:** walk-forward retraining (yearly), calibrated probabilities before ensembling (rank
  average), sequence models (LSTM/Transformer) on the last 60 days per stock.
* **Execution realism:** idle cash earns nothing (understates returns); no slippage beyond the
  0.15%-per-side cost; the stop-loss assumes fills at the stop price.

## 9. Evaluation checklist

| Criterion | Where |
|---|---|
| Problem described with context, end goal and usage; new problem (NSE India, weekly) | §1 |
| Lecture data sources + features | Yahoo, FRED, TA-Lib, growth features (§2) |
| 20+ new features with descriptions | 15 delivery + 22 FII features (§2) |
| New data source (not YFinance/FRED) | NSE delivery + NSE FII archives (§2) |
| > 1M records | NSE delivery table: 5,024,232 rows |
| One combined dataframe; feature sets defined | `features.build_features`, `feature_sets` (§3) |
| 5+ new transformed features | 7 binned dummy sets + ratios/z-scores (§3) |
| EDA, correlation with target | research notebook §2 |
| DecisionTree, RandomForest + more than one model | §4 |
| Custom decision rules | thresholds chosen on valid (§4) |
| Hyper-parameter tuning | `MODEL_GRIDS`, `tuning_results.csv` (§4) |
| New model: deep neural network (PyTorch MLP) | `models.TorchMLPClassifier` |
| Vector simulations, 2+ strategies (`sim1_`...`sim7_`) | §5 |
| Exact simulation with reinvestment | `simulate.exact_simulation` |
| CAGR, Sharpe, Sortino, max drawdown, rolling returns vs benchmark | §5, research notebook |
| Advanced: stop-loss, take-profit, probability sizing, regime filters, max concurrent positions | S2-S5, S8-S11 |
| Beats the benchmark (NIFTY 50) out of sample | S6: 15.1% vs 4.2% CAGR |
| Deep analysis by industry / month / regime, wrong predictions | §5, research notebook §5 |
| Scripts + one notebook running the end-to-end workflow | `src/sma_nse/`, `00_end_to_end_workflow.ipynb` |
| Dependencies managed | `pyproject.toml` + `uv.lock` |
| Cron re-run on the latest data | `scripts/run_daily.sh` |
| Two regimes (file / download) | `--regime file|download` + snapshot |
| Incremental loading, storage outside GitHub | `data.update_*` (§6) |
| Bonus: modular, commented code | `src/sma_nse/` |
| Bonus: monitoring dashboard | FastAPI + Streamlit |
| Bonus: containerisation | Dockerfile + docker-compose |

### Data snapshot

Data is not committed. Download the snapshot (raw tables, trained models, outputs) from Google Drive:
**LINK_TO_BE_ADDED**, then run `uv run python -m sma_nse.snapshot fetch "<link>"`.
