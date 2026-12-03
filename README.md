# Weekly stock predictions for India's NIFTY 100

This is my final project for the [Stock Markets Analytics Zoomcamp](https://github.com/DataTalksClub/stock-markets-analytics-zoomcamp) (2026).

Every trading evening, my system looks at the 100 largest stocks on India's National Stock Exchange
(NSE) and predicts which ones will be higher in one week. It turns those predictions into buy
decisions, tests them on past data, and shows everything in an API and a dashboard.

![Test-period equity curve](docs/img/equity_test.png)

## In short

* **Question:** if I buy a stock at tomorrow's open and sell it 5 trading days later, will I make money?
* **Data:** NSE prices and delivery data (Hugging Face), foreign investor (FII) flows (NSE archive), indices (Yahoo), interest rates (FRED).
* **Models:** Decision Tree, Random Forest, and a neural network in PyTorch.
* **Result:** my Random Forest signals were right **61%** of the time on 2025-26 data (chance is 50%).
  But my portfolio only made **5.0% a year** vs **4.2%** for the NIFTY 50 index. That is not a clear win.
  I explain why below.
* **Tools:** uv, pandas, TA-Lib, scikit-learn, PyTorch, FastAPI, Streamlit, Docker, cron.

## 1. The problem

The course used US stocks with Yahoo and FRED data. I wanted to try India, because NSE publishes two
datasets every day that the US does not:

* **Delivery %:** how much of the day's trading volume buyers actually kept instead of selling the same
  day. Indian traders see high delivery as "real" buying.
* **FII positions:** what foreign institutional investors bought, sold and hold in futures and options.

I wanted to see if these help predict weekly returns.

**How I use it.** A cron job runs every weekday evening. It downloads the new data, updates the
predictions, and writes a list of stocks to buy at the next open. The API and dashboard show the list
and the backtest results.

**How I keep the test honest.** I split the data by time:

| Period | Dates | What I use it for |
|---|---|---|
| Train | 2015-06 to 2022-12 | training the models |
| Valid | 2023-01 to 2024-12 | tuning, choosing thresholds, choosing the strategy |
| Test | 2025-01 to 2026-12 | final results only, never for any choice |

I leave a one-week gap between periods so no trade overlaps two of them.

One thing I want to be open about: after my first test run I changed two settings. I raised the
maximum number of positions from 5 to 10, because the universe grew from 50 to 100 stocks. I also
required a strategy to have at least 50 trades in the valid period before I could pick it, because
the first pick had only 25. Neither change uses test data, but I made them after seeing a test result.

## 2. Data

| Source | What I take | Rows |
|---|---|---|
| **Hugging Face** [`tejhq/indian-markets`](https://huggingface.co/datasets/tejhq/indian-markets) (new) | daily NSE prices for my 100 stocks since 2014, adjusted for splits and dividends | 284k |
| **Hugging Face** (new) | delivery data for **every** NSE stock since 2015 | **5,057,293** |
| **NSE archive** (new) | daily FII futures and options statistics since 2015 | 2,952 days |
| Yahoo Finance | 19 NSE indices (NIFTY 50, Bank, India VIX, sectors) + S&P 500, VIX, USD/INR, Brent, gold | 77k |
| FRED | US and India interest rates | 5k |
| niftyindices.com | the current NIFTY 100 list with industries | 100 |

The Hugging Face dataset is free for personal and research use, so I do not share the data itself.
The pipeline downloads it for you. I checked it against Yahoo, and the prices and split adjustments match.

**Incremental loading:** each run downloads only what is new. For Hugging Face, I keep a list of file
fingerprints and skip files that have not changed. On a normal day that means only the current year's files.

## 3. Features

I join everything into **one table**: one row per stock per day, 257,441 rows and about 300 columns.

| Group | Count | Examples |
|---|---|---|
| Growth | 8 | returns over 1, 3, 5, 10, 21, 63, 126 and 252 days |
| Technical indicators | 42 | RSI, MACD, ADX, ATR, OBV (TA-Lib) |
| Candlestick patterns | 61 | all TA-Lib patterns |
| My own price features | 16 | volatility, distance from moving averages and the 52-week high/low |
| **Delivery (new)** | 15 | delivery % vs its own average, z-score, rank; market-wide delivery breadth |
| **FII (new)** | 22 | foreign buy/sell ratio, net flows in ₹ crore, open-interest changes |
| **Sector (new)** | 7 | sector momentum, stock vs its sector |
| Macro | 100 | index, currency and commodity moves, India VIX, interest rates |
| Categories | 11 | month, weekday, stock, industry, and 7 binned features |

My 7 binned features are: RSI zone, India VIX regime (calm to panic), delivery % bucket, distance from
the 52-week low, 1-year return bucket, FII net buying or selling, and NIFTY above or below its 200-day average.

**No peeking into the future:** US and global data is shifted by one day because those markets close
after India. Monthly data is shifted by one month. The trade enters at the *next* day's open.

## 4. What I found in the data

All the analysis is in [`notebooks/01_research.ipynb`](notebooks/01_research.ipynb).

* About half of all weeks are up (50.8% in train, 53.8% in valid, 49.6% in test), so accuracy alone
  means little. I focus on precision.
* Weeks after a sell-off are more often up. After a panic in India VIX, 55% of weeks were up, compared
  with 50% in calm markets.
* Delivery % on its own is a weak signal.
* The features most linked to next week's return came from my **new sources**: FII stock-option
  positions, India VIX, FII stock-futures buying, and market-wide delivery. All the links are small,
  which is normal for weekly returns.

## 5. Models

I tune each model on the train period, score it on the valid period, and pick a probability threshold
on the valid period. The model only says "buy" above that threshold. Then I retrain on train + valid.

| Model | What I tried | What I picked | Valid AUC | Test AUC | Test precision |
|---|---|---|---|---|---|
| Decision Tree | depth 4-12, min leaf 50/200 | depth 8, threshold 0.55 | 0.532 | 0.510 | 50.6% |
| **Random Forest** | depth 6-14, min leaf 20/100 | depth 10, threshold 0.57 | **0.545** | 0.530 | **61.1%** |
| Neural net (PyTorch) | 2 sizes x 2 dropouts | (256, 64), threshold 0.45 | 0.491 | 0.548 | 52.6% |
| Average of all three | | threshold 0.59 | 0.507 | 0.541 | 56.2% |

The Random Forest was the most reliable model. The neural network did badly in valid and well in test,
which is too unstable to trust. The most important features were market-wide ones: interest rates,
index momentum and FII positions. That told me the model was learning *when* to buy more than *which*
stock to buy.

## 6. Trading simulation

**Simple (vector) simulation:** I put ₹10,000 into every signal and hold it for 5 days. The Random
Forest made **+1.17% per trade** after costs on test. This assumes I have money for every signal.

**Real (exact) simulation:** I start with ₹10 lakh and reinvest gains. I hold at most 10 stocks,
open at most 4 new positions a day, and pay 0.15% on every buy and every sell. I tested 11 strategies,
with stop-losses, take-profits, sizing by probability, and filters that skip trades in bad markets.
I picked the one with the best valid-period Sharpe ratio.

**Test results (2025-01 to 2026-12):**

| Strategy | Return per year | Sharpe | Worst drop | Trades |
|---|---|---|---|---|
| **My pick: Random Forest + probability sizing + 5% stop** | **5.0%** | -0.13 | **-9.1%** | 129 |
| Random Forest, basic | 6.2% | 0.01 | -12.8% | 119 |
| Average of models, basic | 11.1% | 0.36 | -18.0% | 634 |
| **NIFTY 50 buy and hold** | **4.2%** | -0.10 | **-15.6%** | |

(Sharpe uses a 6.5% risk-free rate. The index return excludes dividends.)

My pick roughly matched the index with a smaller worst drop, but it did not clearly beat it. In the
valid period no strategy beat the index. The 11.1% strategy looks better, but I would only have known
that after seeing the test data, so I did not pick it.

## 7. Why 61% correct signals did not make much money

This was the most interesting part of the project:

* **My model times the market. It does not pick stocks.** Almost all of its test signals (3,789 of
  3,798) came when NIFTY was below its 200-day average. Signals appeared on only 9.5% of days, and on
  those days the model flagged about **96 of the 100 stocks** at once.
* **I can only take a few of them.** With 10 slots and 4 new positions a day, I could take about 5% of
  the signals, picked almost at random. The +1.17% per trade is an average over all 96 stocks.
* **My money sat idle.** The portfolio was invested on only 19% of days. Idle cash earns nothing in
  my backtest.
* **When it worked:** sell-offs that ended within a week. In April signals were 93% right, and in
  October 86%.
* **When it failed:** long sell-offs. In February signals were 47% right, and in March 52%.
* **Industries:** Metals (73%) and Oil & Gas (70%) did best. Healthcare (51%) and IT (52%) did worst.

An earlier version of this project, using only the NIFTY 50 stocks with Yahoo prices, showed +15% a
year. With the same method on better data and more stocks, most of that disappeared. My lesson is that
one good backtest does not prove an edge.

## 8. How to run it

```bash
git clone https://github.com/shubhvash/sma-zoomcamp-nse-project.git
cd sma-zoomcamp-nse-project
uv sync                                  # install everything (no API keys needed)

uv run sma-nse --regime download         # get the data, train, predict, simulate (~20 min the first time)
uv run sma-nse --regime file             # same, but only from data already on disk
uv run sma-nse --regime download --no-train   # daily update with saved models (~1-2 min)
```

**Daily cron job** (Indian time, after the data is published):

```bash
30 22 * * 1-5 /path/to/sma-zoomcamp-nse-project/scripts/run_daily.sh            # weekdays
0  10 * * 6   /path/to/sma-zoomcamp-nse-project/scripts/run_daily.sh --retrain  # retrain on Saturday
```

**API and dashboard:**

```bash
uv run uvicorn api.main:app --port 8000      # http://localhost:8000/docs
uv run streamlit run app/dashboard.py        # http://localhost:8501
```

The API has `/signals/latest`, `/predictions`, `/metrics/models`, `/metrics/strategies`, `/trades`,
`/equity`, and `POST /refresh`, which runs the pipeline in the background. The dashboard shows the
latest signals, backtests, model metrics, trades, and a history for each stock.

**Docker:**

```bash
docker compose run --rm pipeline         # run the pipeline once
docker compose up api dashboard          # start the API and dashboard
```

**Notebooks:** [`00_end_to_end_workflow.ipynb`](notebooks/00_end_to_end_workflow.ipynb) runs the whole
pipeline step by step. [`01_research.ipynb`](notebooks/01_research.ipynb) has my analysis. Both work
locally (`uv run jupyter lab`) and in Colab:
[open 00 in Colab](https://colab.research.google.com/github/shubhvash/sma-zoomcamp-nse-project/blob/main/notebooks/00_end_to_end_workflow.ipynb),
[open 01 in Colab](https://colab.research.google.com/github/shubhvash/sma-zoomcamp-nse-project/blob/main/notebooks/01_research.ipynb).

## 9. Code layout

```
src/sma_nse/
  config.py      all settings: dates, stocks, indices, costs
  hf.py          Hugging Face download (incremental), prices, delivery
  data.py        Yahoo, FRED, NSE FII, stock list
  features.py    the combined feature table
  models.py      Decision Tree, Random Forest, PyTorch network, tuning
  simulate.py    vector and exact simulations, metrics
  pipeline.py    runs everything (uv run sma-nse)
  snapshot.py    private backup of my data folder
api/main.py      FastAPI backend
app/dashboard.py Streamlit dashboard
scripts/         run_daily.sh (cron), build_notebooks.py
notebooks/       end-to-end and research notebooks
```

## 10. What I would do next

* **Predict return compared to the index** instead of plain up or down. Then the model would rank
  stocks, and my 10 slots would go to the best ones. I already compute this target
  (`growth_future_5d_excess`).
* **Use past index members.** I use today's NIFTY 100 list for all years, which flatters the results.
* **Test on more time windows** with yearly retraining, to see how stable the results are.
* **Add more NSE data:** open interest by participant type, bulk and block deals, earnings dates.

## 11. Course checklist

| Requirement | Where |
|---|---|
| Problem description | §1 |
| Lecture data and features (Yahoo, FRED, TA-Lib, growth) | §2, §3 |
| New data source with over 1M rows | Hugging Face delivery data, 5,057,293 rows |
| 20+ new features | 15 delivery + 22 FII + 7 sector |
| 5+ transformed features | 7 binned features |
| One combined table and feature sets | `features.py` |
| EDA and correlation with the target | §4, research notebook |
| Decision Tree, Random Forest, plus a new model (PyTorch) | §5 |
| Tuning and custom decision rules | §5 |
| Vector and exact simulations with reinvestment | §6 |
| CAGR, Sharpe, Sortino, drawdown vs benchmark | §6, research notebook |
| Stop-loss, take-profit, sizing, market filters, max positions | §6 |
| Beats the benchmark clearly | **No.** §7 explains why |
| Deep analysis (industry, month, regime, wrong predictions) | §7, research notebook |
| Scripts, notebook, dependencies (uv) | §8 |
| Cron job, two regimes, incremental loading | §8, §2 |
| Bonus: clean code, dashboard, Docker | §8, §9 |
