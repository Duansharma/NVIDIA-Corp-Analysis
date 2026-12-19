# NVIDIA Corp Analysis

[![CI](https://github.com/Duansharma/NVIDIA-Corp-Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/Duansharma/NVIDIA-Corp-Analysis/actions/workflows/ci.yml)
[![Daily data refresh](https://github.com/Duansharma/NVIDIA-Corp-Analysis/actions/workflows/daily.yml/badge.svg)](https://github.com/Duansharma/NVIDIA-Corp-Analysis/actions/workflows/daily.yml)
[![coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/Duansharma/NVIDIA-Corp-Analysis/main/badges/coverage.json)](https://github.com/Duansharma/NVIDIA-Corp-Analysis/actions/workflows/ci.yml)

A small data pipeline that collects daily prices and SEC filings for a stock, lines them up with major news events, and measures how much the stock is moving against its sector and the market. NVIDIA (NVDA) is the main subject; any ticker can be added in `config.yaml`, and six more chip stocks are already configured (AMD, AVGO, TSM, MU, INTC, QCOM).

It started as an analysis of November 2026, one of NVIDIA's most volatile months: seven straight weekly losses, the CEO resigning and being reinstated 11 days later, a 14% one day drop on Nov 20, and a 31% one day jump on Nov 23.

**[Open the live dashboard](https://duansharma.github.io/NVIDIA-Corp-Analysis/)**: interactive charts for all seven chip stocks, including a section on whether NVIDIA's November selloff spread to the others, rebuilt from the warehouse after every daily run. The [dbt docs](https://duansharma.github.io/NVIDIA-Corp-Analysis/dbt/) show every SQL model, its columns and tests, and the lineage graph.

## November 2026: what the data shows

NVIDIA fell **25.5%** in November 2026, 11.4 points worse than the chip sector (SMH) and 22.4 points worse than the S&P 500. By Nov 20 it was **47.5% below** its Oct 6 record close, the third deepest drawdown since 2018 after 2022 (66%) and late 2018 (56%). Realized volatility hit **138% annualized**, the most volatile month in the data, above March 2020 (129%).

Most of that fall was about NVIDIA, not the sector. In the months before, NVDA had been moving only about half as much as the chip sector (a market model beta near 0.54), so its day by day reaction to news can be separated from the sector's. Measured that way, on each event's first trading day:

| Event | Day | NVDA | Beyond the sector | Significant at 5% |
|---|---|---|---|---|
| China chip report | Nov 5 | -9.3% | -3.3% | no (but -14.9% over 4 days, significant) |
| Board opens probe into the CEO | Nov 9 | -4.3% | -7.1% | yes |
| Jensen Huang resigns | Nov 12 | -4.3% | -3.8% | yes |
| Q3 earnings | Nov 18 | -2.9% | -2.9% | no |
| SEC probe made public | Nov 20 | -14.0% | -8.3% | yes |
| Huang reinstated as CEO | Nov 23 | +31.5% | +23.4% | yes (t = 13) |

The governance news moved the stock; the earnings release did not. The peers tell the same story: in November AMD finished 1.2 points behind the sector and Broadcom 13.5 points ahead of it, so this was an NVIDIA selloff rather than a chip selloff. Earnings have also stopped helping: only one of NVIDIA's last four releases was followed by a gain, against about half of the 34 before.

A caveat on reading the longer windows: November's events overlap, so a [0,3] or [0,10] window often contains the next event. Day 0 is the cleanest read.

![NVDA November 2026](charts/nvda.png)

## What it does

| Step | Script | Output |
|---|---|---|
| Daily prices (OHLCV) from Yahoo Finance | `src/fetch_prices.py` | `data/prices.csv` |
| 8-K filings from SEC EDGAR | `src/fetch_filings.py` | `data/filings.csv` |
| Daily % change, drawdown from high, 20 day volatility, big move flags | `src/analyze.py` | `data/analysis.csv`, `data/big_moves.csv`, `charts/nvda.png` |
| Event log tying dates to news, with sources | hand curated | `data/events.csv` |
| Daily closes for the seven chip stocks, SMH, QQQ and SPY | `src/market_data.py` | `data/market_closes.csv` |
| Relative performance: rolling beta and correlation, monthly returns vs peers | `src/compare.py` | `data/relative_performance.csv`, `data/monthly_vs_peers.csv`, `charts/relative_performance.png` |
| Event study: reaction to each event, raw and vs the sector | `src/event_study.py` | `data/event_study.csv`, `charts/event_study.png` |
| Next month's volatility: naive, GARCH and ridge forecasts with a walk forward backtest | `src/forecast.py` | `data/vol_forecast_scores.csv`, `charts/vol_forecast.png` |
| How fast each event's move happened: gap, first 15 and 60 minutes, premarket and after hours | `src/intraday.py` | `data/intraday_reactions.csv`, `charts/intraday_reactions.png` |
| One month across all seven chip stocks: returns, correlation with NVDA, moves on NVIDIA's event days | `src/sector.py` | `data/sector/`, `charts/sector_<month>.png` |

A GitHub Actions workflow (`.github/workflows/daily.yml`) runs the pipeline every weekday after the market closes and commits the updated data. The paths above are NVDA's; other tickers write the same files to their own folders (see below).

## The dashboard

`src/dashboard.py` builds the live page from the warehouse after every daily run. For each ticker it has the price with events marked, the event study, the comparison with the sector, market and peers, monthly stats, volatility regimes, next month's volatility forecast against what happened, drawdowns, earnings reactions, intraday paths around recent events, and the unexplained big moves with a suggested headline for each. The chip sector section is shared by every ticker.

Range buttons (3M, 6M, 1Y, YTD, All) trim every time chart and the dated tables to the same window. The sector section is a fixed month, so it doesn't change. The page has a dark mode and a narrow layout for phones.

The page used to be one 5.6 MB file with plotly.js and every ticker's data inside it. Now it is a 16 KB page: plotly.js comes from a pinned CDN with a subresource integrity hash, so a changed file is refused by the browser, and each ticker's data is a JSON file in `site/data/` loaded when you pick the ticker (about 940 KB for all seven, 180 KB for NVDA). A test checks that the hash matches the plotly.js bundled with the Python package, so the pinned version can't drift.

    python src/dashboard.py             # site/index.html plus site/data/*.json
    python src/dashboard.py --offline   # one self contained site/index.html, works without a network

## Configuration: any ticker

Everything about a stock lives in `config.yaml`: its SEC CIK, sector benchmark, peers, events file and output folders, plus the shared benchmarks (SPY for beta, SMH and QQQ for the event study), history windows and every threshold. No script hard codes a ticker.

```yaml
tracked: [NVDA]              # what the workflows run every day
tickers:
  AMD:
    name: Advanced Micro Devices
    cik: "0000002488"
    sector: SMH
    peers: [NVDA, AVGO]
    events: data/tickers/AMD/events.csv
    data_dir: data/tickers/AMD
    charts_dir: charts/AMD
```

Seven chip stocks are configured: NVDA, AMD, AVGO, TSM, MU, INTC and QCOM. NVDA keeps its original locations (`data/`, `charts/`), and the rest write the same set of files to `data/tickers/<TICKER>/` and `charts/<TICKER>/`. All tickers share the one warehouse, and every table has a `ticker` column. Only NVDA is in `tracked`. The others are refreshed by the monthly run, which also fetches their daily bars, so they have dashboard pages without the daily run opening unexplained move issues for them. Their event logs only cover the moves the quality checks flag, not every 5% day.

Filing fetches check that EDGAR lists the configured ticker for the CIK, so a typo stops the run instead of storing another company's filings. TSMC is the exception among the seven: as a foreign private issuer it files 6-K and 20-F, never 8-K, so there is no item 2.02 to date its results. Its quarterly results days are logged in `data/tickers/TSM/events.csv` with the short label `Earnings`. The earnings reactions use those rows for any ticker that has no earnings 8-Ks.

`acknowledged_data_issues` in `config.yaml` lists data quirks that were checked and can't be fixed at the source. One example is a TSM adjusted close that Yahoo repeats for 3 sessions in April 2018. A matching quality error becomes a warning that still appears in the report, with the note.

`src/pipeline.py` runs every step for one or more tickers:

```bash
python src/pipeline.py daily                       # everything in `tracked`
python src/pipeline.py daily --tickers AMD AVGO
python src/pipeline.py monthly --from 2025-01 --to 2026-11 --tickers AVGO
```

Each script also takes `--ticker`, for example `python src/run_month.py --month 2026-11 --ticker AMD`. Both workflows have a `tickers` box when run by hand.

**To add a stock:** add it under `tickers` with its CIK from [EDGAR](https://www.sec.gov/search-filings), create its events file (`date,short,event,source,after_close`), and run `python src/pipeline.py daily --tickers SYMBOL`. Add it to `tracked` to run it every day. The quality checks will fail on any big move the events file doesn't explain, so seed it with the stock's major days.

## Warehouse (DuckDB)

All data lives in a small warehouse: one Parquet file per table in `data/warehouse/`, queried with DuckDB.

| Table | Key | How it's written |
|---|---|---|
| `prices` | ticker, date | upsert: new days added, corrected days replaced |
| `market_closes` | date, ticker | upsert, long format (one row per ticker per day) |
| `events` | ticker, date, short | replaced from each ticker's events file each run |
| `filings` | accession | upsert, with the ticker it belongs to |
| `event_study` | ticker, event_date, kind, label | replaced per ticker each run, so removed events disappear |
| `monthly_summary` | ticker, month | upsert: the stock vs its sector and the market |
| `monthly_returns` | ticker, month, symbol | upsert: every comparison symbol's return that month |

Every load is idempotent: running the same load twice leaves the files byte for byte identical. The schema lives in `src/schema.py`, and a load with an unknown column fails instead of silently changing the table.

**Why Parquet files instead of one `.duckdb` file:** a DuckDB database file is a single binary blob that gets rewritten on every change, so each daily commit would store a full new copy in git history. Per table Parquet files are compressed, written in sorted key order, and only change when their data does. DuckDB reads them directly, so you still get full SQL.

The CSVs in `data/` are now generated from these tables, so anything that read them before still works.

```bash
python src/query.py                      # example queries
python src/query.py --list
python src/query.py --ticker AMD             # the same examples for another ticker
python src/query.py --sql "SELECT ticker, month, month_return_pct, stock_minus_sector_pct FROM monthly_summary ORDER BY month DESC LIMIT 6"
python src/warehouse.py info             # row counts and sizes
```

Example queries in `src/query.py` include the events ranked by how much of the move was specific to the stock, months where it trailed its sector, every earnings reaction joined to its filing time, peer returns by month, and the worst days next to SPY and SMH.

**Column names are generic** so the same tables hold every ticker: the stock's own event returns are `stock_0d_pct`, `stock_3d_pct` and `stock_10d_pct` (these were `nvda_..._pct` before), and the monthly summary has `stock_minus_sector_pct`, `stock_minus_market_pct`, `beta_vs_market` and `corr_vs_market`. Each ticker's `monthly_summary.csv` still shows every comparison symbol's return as a `{SYMBOL}_return_pct` column. Tables written before this change are converted with `python src/warehouse.py upgrade`.

## dbt models on the warehouse

`dbt/` rebuilds the main outputs in SQL with [dbt-duckdb](https://github.com/duckdb/dbt-duckdb), reading the Parquet tables in `data/warehouse/` in place. The Python pipeline is still the source of truth; dbt is a second, independent implementation that has to agree with it, plus documented, tested tables that are easy to query.

| Layer | Models | What they hold |
|---|---|---|
| Seeds | `tickers`, `nyse_months` | Each ticker's sector and market benchmark and whether the daily run covers it, and the first and last NYSE session of every month. Both are written by `dbt/make_seeds.py` from `config.yaml` and exchange_calendars. |
| Staging | `stg_prices`, `stg_market_closes`, `stg_events`, `stg_filings` | Typed views over the warehouse tables, with daily returns. |
| Marts | `fct_daily_returns` | One row per stock and day since 2018: return, sector and market return, running high, drawdown, big move flag. |
| | `mart_monthly_summary` | The monthly summary: price path, volatility, big move days, returns vs SMH and SPY, beta, correlation, regime. |
| | `mart_volatility_regimes` | Each month's realized volatility, calm/normal/stressed label (numpy style percentile cutoffs of complete months) and forward returns. |
| | `mart_drawdowns` | Every 10%+ peak to recovery episode, found with window functions instead of a loop. |

**Tests (62 in all).** Generic ones: unique keys (a small `unique_combination` test), not null, positive prices, values in range, accepted values for regimes and drawdown status, and relationships from every ticker column to the `tickers` seed. Four comparison tests check the SQL against the Python tables: the monthly summary, the regimes and the drawdowns must have the same rows and match within rounding (0.02 points, 0.1 on volatility), and each symbol's daily returns compounded over a month must equal the monthly return Python stored. Tickers outside `tracked` only refresh in the monthly run, so for them the comparisons skip the unfinished month. A ticker's first month in `prices` is also skipped, because Python fetched one earlier close to start it.

**In the daily run** dbt builds after the pipeline and before the commit. A failing test fails the run like a failed quality check, nothing is saved, and an issue labelled `dbt` lists the failing tests. The docs, with the lineage graph, are published at [/dbt/](https://duansharma.github.io/NVIDIA-Corp-Analysis/dbt/) next to the dashboard. `tests/test_dbt.py` runs the same build in pytest.

Run it locally:

```bash
pip install -r requirements.txt
python dbt/make_seeds.py
cd dbt && dbt build --profiles-dir .          # models and tests
dbt docs generate --profiles-dir . && dbt docs serve --profiles-dir .
```

The models go into a throwaway `dbt/target/nvda.duckdb` (set `DBT_DUCKDB_PATH` to put it elsewhere, and `WAREHOUSE_DIR` to read another warehouse). What dbt adds over the Python: tested contracts on every table, a cross check that catches a change in one implementation that the other doesn't share, SQL marts anyone can query, and browsable docs.

## Data quality checks

Every run checks the data before anything is committed. If an error is found, the run stops, nothing from it is saved, and a GitHub issue labeled `data-quality` is opened with the report. A repeat failure adds a comment to the same open issue instead of opening a new one.

| Check | What it catches | Severity |
|---|---|---|
| `missing_sessions` | an NYSE trading day with no row (uses the real NYSE calendar, holidays included) | error |
| `extra_dates` | a row on a weekend or market holiday | error |
| `duplicate_dates` | the same date twice | error |
| `bad_bar` | missing, zero or negative close; high or low inconsistent with open and close | error |
| `stale_close` | the same close 3 sessions in a row (a frozen feed) | error |
| `stale_feed` | latest row more than 2 sessions behind the last completed session | error |
| `unfinished_session` | a row for today while the market is still open (Yahoo fills the close with the live price); the download scripts skip these, and this check is the backstop | error |
| `possible_split` | a day's move matching a split ratio, meaning prices may be unadjusted | error |
| `spike_reversal` | a 20%+ move that fully reverses the next day, a classic bad print | error |
| `outlier_move` | a move over 10 robust standard deviations with no logged event and no sector move | error for NVDA, warning for peers |
| `source_mismatch` | NVDA's two separate downloads disagree on a day's return by over 1% | error |

A real but unexplained big NVDA move fails the check until it's added to `data/events.csv`, which keeps the event log complete. Moves the chip sector shared are reported as warnings.

The latest result is always in `data/quality_report.md`. Run the checks yourself with `python src/quality.py`. The monthly runner also checks the prices it downloads before analyzing any month.

## Volatility regimes, drawdowns and earnings

`src/analytics.py` adds three longer view analyses for each ticker, stored as warehouse tables (`volatility_regimes`, `drawdowns`, `earnings_reactions`) with CSVs and charts. History now starts in January 2018 so there are enough quarters and months to compare.

**Volatility regimes.** Each month's realized volatility (daily returns, annualized) is labeled calm, normal or stressed: below the 33rd percentile of all complete months is calm, above the 67th is stressed. `regime_summary.csv` shows what returns followed each regime, one and three months later. The cutoffs use the whole sample, so this describes the past rather than forecasting. Each month's label is also in the monthly summary (`vol_regime`) and its `summary.json`.

**Drawdowns.** Every fall of 10% or more from a high, in `drawdowns.csv`: the peak, the trough, the depth, trading days from peak to trough, trading days from trough back to the old high, or `open` if it hasn't recovered yet.

**Earnings reactions.** Every quarterly earnings release is found from the 8-K filings (item 2.02), going back through EDGAR's older filing pages. Releases come after the close, so day 0 is the next session; a release before the open counts the same day. For each one: the next session's move and the 3 day move (days 0 to 2), raw, minus the sector, and from the market model with a significance flag. The model leaves out the days around the other earnings releases. `earnings_summary.csv` compares the last four releases with the ones before. The `quarter` column is the calendar quarter of the reaction, not NVIDIA's fiscal quarter.

Earnings releases now also count as explanations in the data quality checks, since the longer history includes several earnings day jumps.

The percentile cutoffs and drawdown threshold are under `analytics` in `config.yaml`.

![Earnings reactions](charts/earnings_reactions.png)

## Intraday reactions: how fast did it happen?

`src/intraday.py` stores intraday bars for the sessions around each event and measures how fast each move happened. Yahoo's free history is short, and shorter the finer the bars. The daily run checks the limits against Yahoo and writes the result to `data/intraday_coverage.json`. On Dec 18, 2026 they were:

| Bars | Served back to | Checked |
|---|---|---|
| 1 minute | about 30 days (bars at 28 days, none at 35) | yes |
| 5 minute | about 60 days (bars at 55, none at 65) | yes |
| 1 hour | about 2 years (bars at 700 days, none at 740) | yes |

All three include premarket and after hours trading. For every event, the run fetches day 0, the session after it, and the event's own session for after close news, at the finest interval Yahoo still has. Those bars go into the `intraday_bars` table and are never deleted. The daily run collects new events while Yahoo still has 1 minute bars for them, so the minute data stays after Yahoo ages it out. Events more than 2 years old have no intraday data, and an event logged after 30 days only gets 5 minute or hourly bars.

Each event's day 0 is measured from the previous close, in the `intraday_reactions` table and `data/intraday_reactions.csv`:

* the gap at the open
* the move after 15 and 60 minutes, and each as a share of the full day
* the last premarket trade
* for after close news, the after hours move
* the close

The 15 minute number needs 1 or 5 minute bars. Hourly bars only give the first hour. A share over 100% means the stock was further along at that point than at the close, so the move partly reversed.

**Which events have which bars.** Minute bars: the SEC probe (Nov 20), the reinstatement (Nov 23), the Shanghai report (Nov 27) and the Dec 10 executive 8-K. 5 minute bars: the China chip report (Nov 5), the board probe (Nov 9), Huang's resignation (Nov 12) and Q3 results (day 0 Nov 18). Hourly only: the 22 earlier events back to January 2025.

**What November shows**

| Day 0 | Event | Bars | Gap | After 15 min | After 60 min | Close |
|---|---|---|---|---|---|---|
| Nov 05 | China chip report | 5m | -2.1% | -4.1% | -6.9% | -9.3% |
| Nov 09 | Board probe | 5m | -7.9% | -5.6% | -4.0% | -4.3% |
| Nov 12 | Huang resigns | 5m | -14.1% | -8.0% | -5.1% | -4.5% |
| Nov 18 | Q3 results (after close Nov 17) | 5m | +2.4% | -0.6% | -1.1% | -2.9% |
| Nov 20 | SEC probe | 1m | -1.7% | -4.4% | -5.0% | -13.8% |
| Nov 23 | Huang reinstated | 1m | +32.8% | +28.3% | +35.1% | +31.3% |

The governance news was priced at once, then partly reversed. The board probe and the resignation hit hardest at the open: NVDA was 13% down in premarket before the resignation, and it won back two thirds of the gap within an hour. The reinstatement came out before the open, and the jump happened in premarket: about +8% at 8:54 AM, then +23% three minutes later and +33% by the open. The stock then held there. The China report and the SEC probe worked the other way: small gaps, then selling all day. The SEC probe day ended -13.8% after being only -5% at 10:30. The Q3 results gained 3.9% after hours and opened up 2.4%, then turned into a 2.9% loss.

![NVDA intraday paths on recent event days](charts/intraday_reactions.png)

## The chip sector: did NVIDIA's selloff spread?

`src/sector.py` compares a month across all seven chip stocks against NVDA. It reports each stock's return against SMH and NVDA, its correlation and beta with NVDA's daily returns that month against the year before, and every stock's move on each of NVIDIA's event days. The monthly run builds it for the month it stores. Output: `data/sector/<month>_comparison.csv`, `_event_moves.csv` and `_spillover.csv`, the `sector_comparison` and `sector_event_moves` tables, `charts/sector_<month>.png` and a dashboard section.

**November 2026.** SMH fell 14.0% for the month.

| Stock | Return | vs SMH | vs NVDA | Corr with NVDA, Nov | Corr, prior year |
|---|---|---|---|---|---|
| NVDA | -25.5% | -11.4 | | | |
| MU | -22.0% | -7.9 | +3.5 | 0.79 | 0.45 |
| AMD | -15.3% | -1.2 | +10.2 | 0.47 | 0.53 |
| TSM | -10.0% | +4.0 | +15.4 | 0.83 | 0.66 |
| INTC | -10.0% | +4.1 | +15.5 | 0.79 | 0.40 |
| AVGO | -0.5% | +13.5 | +24.9 | 0.42 | 0.53 |
| QCOM | +3.6% | +17.6 | +29.1 | 0.66 | 0.20 |

**Partly. The shocks that hit the whole market spread, and NVIDIA's own governance news did not.**

* **These days hit every stock.** On the China chip report (Nov 5), every stock fell 9 to 18%. AMD and MU (-17%) fell further than NVDA (-9%). On the SEC probe day (Nov 20), all seven fell 7.5 to 14%. On the reinstatement day (Nov 23), all seven rose: NVDA 31.5% and the others 3 to 19%. SPY moved 3.6 to 4.7% on all three days, so these were market days as much as NVIDIA days.
* **These days moved NVIDIA alone.** On the board probe (Nov 9), NVDA fell 4.3% while every peer rose: AMD +13.3%, AVGO +8.8%. When Huang resigned (Nov 12) and on Q3 results (Nov 18), NVDA fell 4.3% and 2.9% while AMD and AVGO gained 3.6 to 5.9%. Money rotated toward NVIDIA's closest rivals.
* **Correlation went up where it was lowest.** MU, INTC, QCOM and TSM tracked NVDA much more closely in November than over the prior year (QCOM 0.20 → 0.66, INTC 0.40 → 0.79). AMD and AVGO, which gained the most on NVIDIA's own bad news, tracked it less.
* **By the end of the month:** MU fell almost as far as NVDA. AMD fell about as much as the sector. AVGO and QCOM finished flat or up.

SMH holds about a fifth NVDA, so "vs SMH" understates spillover a little on NVIDIA's own days. The raw moves and SPY's move are in `_event_moves.csv`.

![Chip stocks in November 2026](charts/sector_2026-11.png)

## Volatility forecasts

`src/forecast.py` forecasts next month's realized volatility three ways and backtests them walk forward from mid 2019. Each forecast is refit using only data up to the end of its origin month.

* **Naive**: next month repeats this month. This is the baseline.
* **GARCH(1,1)** with the `arch` package: fit on every daily return so far, with the variance forecast averaged over next month's trading days.
* **Ridge regression** on log volatility. The features are this month's and last month's volatility, the 3 and 6 month averages, SPY's volatility, the drawdown, the month's return and how many events were logged. It trains only on outcomes already known at the origin. Features outside the training range are clipped, and so is the forecast, so a record month can't send it anywhere.

Backtest over 88 months (targets Aug 2019 to Nov 2026), in volatility points. A ratio below 1 beats the baseline. The p value is a Diebold Mariano test of whether the difference in squared error could be luck. "Regime hit" is how often the forecast lands in the same calm, normal or stressed bucket as the actual month, with the bucket cutoffs also taken only from past months.

| Ticker | Model | RMSE | MAE | RMSE vs naive | MAE vs naive | p vs naive | Regime hit |
|---|---|---|---|---|---|---|---|
| AMD | naive | 23.3 | 16.7 | 1.00 | 1.00 |  | 41% |
| AMD | garch | 19.3 | 14.8 | 0.83 | 0.89 | 0.03 | 45% |
| AMD | ridge | 21.6 | 15.2 | 0.93 | 0.91 | 0.34 | 36% |
| AVGO | naive | 22.4 | 13.5 | 1.00 | 1.00 |  | 49% |
| AVGO | garch | 18.6 | 11.8 | 0.83 | 0.87 | 0.08 | 49% |
| AVGO | ridge | 19.3 | 12.4 | 0.86 | 0.92 | 0.15 | 49% |
| NVDA | naive | 23.6 | 15.8 | 1.00 | 1.00 |  | 42% |
| NVDA | garch | 20.4 | 14.9 | 0.86 | 0.94 | 0.04 | 49% |
| NVDA | ridge | 21.8 | 14.5 | 0.92 | 0.92 | 0.31 | 41% |

**What this shows.** GARCH beats the baseline for all three stocks, cutting RMSE by 13 to 17%. That gain is significant at 5% for NVDA and AMD, and close to it for AVGO (p = 0.08). Ridge also has lower RMSE than the baseline (7 to 14%), but **no ridge gain is statistically significant**, and its regime hit rate is no better than naive. For NVDA and AMD it is worse. None of the models saw November 2026 coming: NVDA's 138% month followed a 32% October, and every forecast for it was under 50%. Volatility forecasts are good at "it stays high after a shock" and bad at the shock itself. Regime hits of 36 to 49% beat a random guess (33%), but not by much.

Forecasts for December 2026, made at the end of November:

| Ticker | Naive | GARCH | Ridge |
|---|---|---|---|
| AMD | 130% | 69% | 66% |
| AVGO | 84% | 68% | 55% |
| NVDA | 138% | 122% | 138% |

The ridge forecast for NVDA sits at the top of its training range (138%) because it is clipped there.

The forecasts are stored in the `vol_forecasts` table (one row per target month and model, with the outcome once it's known). The scores go in `vol_forecast_scores` and `vol_forecast_scores.csv`, and the chart is `charts/vol_forecast.png` (`charts/<TICKER>/` for others). Each month's `summary.json` and the `monthly_summary` table carry the next month's forecasts as `next_month_vol_naive_pct`, `next_month_vol_garch_pct` and `next_month_vol_ridge_pct`. Both pipeline modes rerun the backtest, which takes about 2 seconds per ticker.

![NVDA volatility forecasts vs actual](charts/vol_forecast.png)

## Unexplained big moves

Every daily run lists each day the stock moved 5% or more and checks it against the event log and the SEC filings. A move counts as explained when an event or filing has its day 0 within 1 trading day of it (same day 0 rule as the event study, so after hours news counts for the next session). The full list, explained or not, is in each ticker's `unexplained_moves.csv`.

Moves nothing explains become GitHub issues labeled `unexplained-move`:
* **New moves** (the last 5 sessions) get one issue each, with the move, the sector's move, the abnormal move vs the sector, likely causes from the news, and a ready to paste row for the events file. The issue stays open, and out of the backlog, until the move is logged.
* **Older moves** go in a single backlog issue per ticker, edited in place each day, instead of dozens of issues.
* **Logging the event closes the issue** on the next run, and the backlog shrinks the same way.
* Every issue carries a hidden marker, so reruns never open duplicates and an issue you close by hand is never reopened.

Issues are only opened for the tickers a run covers (everything in `tracked`, or the workflow's `tickers` box). Preview what would change with `python src/unexplained.py --issues --dry-run`. The 5% threshold, the 1 session window and the 5 session cutoff are in `config.yaml`.

### Suggested causes from the news

Each unexplained move also gets a short list of headlines that might explain it (`src/news.py`). The search covers the day before the move and the day itself, using the free [GDELT DOC API](https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/) first and Google News RSS if GDELT doesn't answer. Headlines that don't name the company are dropped, and the rest are scored on whether they talk about the stock, whether their direction matches the move (a drop for a drop), cause words such as probe, downgrade, export or earnings, whether the source is a major outlet, and timing. Near duplicates are merged.

The issue shows the top 5 with links, plus the best one already written as an `events.csv` row, with the right date and the after close flag set when the story broke the evening before. The backlog issue gets the top headline for each move. **Nothing is ever written to the event log automatically.** The ranking is keyword based and can be fooled, so the row is a starting point: read the article, then paste it.

Searches are cached in each ticker's `news_cache/` folder, so a move is only looked up once; moves from the last 2 days are searched again on each run while the news settles. A run makes at most 40 searches, waits 5 seconds between GDELT calls as it asks, and stops using a source after 3 failures in a row. If no source answers, issues keep what they already say. Try one move by hand with `python src/news.py NVDA 2026-12-04 -7.8`, or turn the feature off with `--no-news`.

## Event study

For every event in a ticker's events file (and every 8-K in its `filings.csv`), `src/event_study.py` measures the stock's return on the event day (day 0), over days 0 to 3, and over days 0 to 10, and asks how much of it was specific to the company. It answers two ways:

* **Market adjusted** (`abn_vs_SMH_*`, `abn_vs_QQQ_*`): the stock's return minus the benchmark's over the same window. Simple, but it assumes the stock moves one for one with the benchmark.
* **Market model** (`mm_sector_*`, `mm_market_*`): the standard approach in finance research. For each event it fits `stock return = alpha + beta x benchmark return` on the 120 trading days that end 10 days before day 0, separately against the stock's sector (SMH) and the market (SPY). Days around other news events and earnings are left out of the fit, so one shock doesn't distort the next event's baseline. The abnormal return is what actually happened minus what the fit predicts. These are summed into cumulative abnormal returns (CAR) for days [0,0], [0,3] and [0,10].

Each CAR has a **t statistic** and a **significance flag at 5%** (`mm_sector_sig_0d` and so on). The variance includes the uncertainty from estimating alpha and beta, not just the day to day noise. A test on synthetic data with no real events confirms that about 5% of placebo events come out significant, as they should. `mm_sector_n` shows how many days went into the fit; an event needs at least 60, which the history (from January 2018) easily covers.

In the chart, significant abnormal returns are solid with a star and the rest are faded.

**Reading the longer windows:** when events cluster, as NVIDIA's did in November 2026, the [0,3] and [0,10] windows of one event contain the next event. For example, the 3 day window after the Nov 18 earnings includes the Nov 23 reinstatement, so its +10% CAR is mostly that later news. Day 0 is the cleanest read for clustered events.

Day 0 is the first trading day on or after the event date. Set `after_close` to `True` for events announced after the market closed, such as earnings, so day 0 becomes the next trading day. The estimation settings are under `market_model` in `config.yaml`.

### SEC filings

`src/fetch_filings.py` pulls NVIDIA's 8-K filings from SEC EDGAR every day, and each one becomes an event in the study:
* **Readable labels:** item codes become plain names, so `2.02,9.01` shows as "8-K: Earnings results" and `5.02` as "8-K: Executive or director change".
* **Correct reaction day:** EDGAR records when each filing was accepted (in UTC, converted to Eastern time with daylight saving). Anything accepted at or after 4:00 PM Eastern is measured from the next trading day, which is when the market actually reacts to after hours earnings.
* **No double counting:** a filing whose day 0 matches a news event in `events.csv` is flagged in `same_day_as_news`, so you can filter it out when counting distinct events.

![Event study](charts/event_study.png)

## Relative performance

`src/compare.py` puts NVDA next to the chip sector (SMH), the Nasdaq 100 (QQQ), the S&P 500 (SPY), AMD and Broadcom (AVGO):
* **Beta:** how much NVDA moves when the benchmark moves 1%, overall and on a rolling 60 trading day window
* **Correlation:** rolling 60 day correlation with SPY and SMH, which shows when NVDA trades on its own news
* **Monthly returns vs peers:** every ticker's monthly return, plus the stock minus its sector and minus SPY

![Relative performance](charts/relative_performance.png)

## Any month, stored

`src/run_month.py` runs the full analysis for any month, or a range of months, and saves the results in the repo:

```
data/months/2026-11/
  prices.csv       daily OHLCV for the month
  analysis.csv     daily % change, drawdown, 20 day volatility
  big_moves.csv    days moving 5% or more, matched to events.csv
  chart.png        price and daily % chart with events marked
  summary.json     the month's headline numbers and every comparison symbol's return
  relative.csv     daily returns, rolling beta and correlation vs the market and sector
  event_study.csv  events whose day 0 falls in the month, with abnormal returns
data/monthly_summary.csv   one row per month: return, high, low, max drawdown,
                           best and worst day, realized volatility, big move days,
                           peer returns, stock minus sector and market, beta and correlation vs SPY
```

```bash
python src/run_month.py --month 2026-11            # one month
python src/run_month.py --month previous           # last full month
python src/run_month.py --month current            # month to date
python src/run_month.py --from 2025-01 --to 2026-11  # backfill a range (one download)
python src/run_month.py --month 2026-11 --ticker AMD # goes to data/tickers/AMD/months/2026-11/
```

Rerunning a month overwrites its folder and replaces its row in `monthly_summary.csv`, so there are never duplicates. The `complete` column shows whether the month had finished when it was stored.

On GitHub, this runs automatically:
* **Monthly analysis** (`monthly.yml`) stores the month that just ended, on the 1st of every month. You can also run it by hand from the Actions tab: enter a single month, or fill in `from_month` and `to_month` to backfill a range (a range overrides the month box).
* **Daily data refresh** also updates the current month's folder every weekday.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export SEC_USER_AGENT="Your Name your.email@example.com"   # SEC requires this
python src/pipeline.py daily                                # every step for every tracked ticker
```

To try the analysis without any network access, run it on the bundled November 2026 closes:

```bash
python src/run_month.py --month 2026-11 --prices-file data/sample_nov2026.csv
```

Run the tests with `pytest -q`.

## Turning on the daily refresh

1. In the repo settings, add a secret named `SEC_USER_AGENT` with your name and email. SEC EDGAR requires this to identify who is downloading. Filings are skipped without it. (Already set for this repo.)
2. Under Actions, enable workflows and run **Daily data refresh** once by hand to check it works.

## Contributing: running the checks

Every push and pull request runs the CI workflow (`.github/workflows/ci.yml`) with three jobs: **ruff** for lint and formatting, **mypy** on `src/`, and **pytest** with coverage (the dbt build runs as one of the tests). Each run's summary page has a coverage table by file. On `main` the coverage badge above is updated by committing `badges/coverage.json`, which shields.io reads, so no outside account is needed. Data commits from the daily and monthly runs skip CI because they don't change code.

The same checks locally:

```bash
pip install -r requirements-dev.txt
ruff check            # lint (add --fix for the safe fixes)
ruff format           # format; CI runs ruff format --check
mypy                  # type check src/
pytest --cov          # tests with a coverage report
```

All tool settings are in `pyproject.toml`. Ruff runs pycodestyle, pyflakes, import sorting, bugbear, pyupgrade, simplify and ruff's own rules at a 120 character line length. Mypy checks function bodies even without annotations (`check_untyped_defs`). pandas is treated as untyped: pandas-stubs flags so much correct DataFrame code that its errors would hide real ones. yfinance, exchange_calendars, plotly, scipy, matplotlib and duckdb don't ship the types mypy needs, so they are treated the same way.

Coverage is about 83% of `src/`. The gaps are mostly the network code: downloads from Yahoo and EDGAR, and the GitHub issue client. Tests replace those with fixtures, so the parsing and logic around them is covered.

## Notes and limits

* `yfinance` is an unofficial Yahoo Finance client. It can break or get rate limited. For anything production grade, swap `fetch_prices.py` to an official API such as Polygon.io, Tiingo, or Alpha Vantage.
* `data/sample_nov2026.csv` holds closes taken from news coverage. The Nov 24 and Nov 25 closes are derived from the reported daily percentage moves.
* `data/events.csv` is maintained by hand. Add a row whenever a news event explains a big move.
* This is a data project, not investment advice.
