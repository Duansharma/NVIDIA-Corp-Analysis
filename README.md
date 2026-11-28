# NVIDIA Corp Analysis

A small data pipeline that collects NVIDIA (NVDA) daily prices and SEC filings, lines them up with major news events, and measures how much the stock is moving.

It started as an analysis of November 2026, one of NVIDIA's most volatile months: seven straight weekly losses, the CEO resigning and being reinstated 11 days later, a 14% one day drop on Nov 20, and a 31% one day jump on Nov 23.

![NVDA November 2026](charts/nvda.png)

## What it does

| Step | Script | Output |
|---|---|---|
| Daily prices (OHLCV) from Yahoo Finance | `src/fetch_prices.py` | `data/prices.csv` |
| 8-K filings from SEC EDGAR | `src/fetch_filings.py` | `data/filings.csv` |
| Daily % change, drawdown from high, 20 day volatility, big move flags | `src/analyze.py` | `data/analysis.csv`, `data/big_moves.csv`, `charts/nvda.png` |
| Event log tying dates to news, with sources | hand curated | `data/events.csv` |

A GitHub Actions workflow (`.github/workflows/daily.yml`) runs the pipeline every weekday after the market closes and commits the updated data.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/fetch_prices.py --start 2025-01-01
export SEC_USER_AGENT="Your Name your.email@example.com"   # SEC requires this
python src/fetch_filings.py --since 2026-01-01
python src/analyze.py --since 2026-09-01 --threshold 5
```

To try the analysis without any network access, run it on the bundled November 2026 closes:

```bash
python src/analyze.py --prices data/sample_nov2026.csv
```

Run the tests with `pytest -q`.

## Turning on the daily refresh

1. In the repo settings, add a secret named `SEC_USER_AGENT` with your name and email (optional; filings are skipped without it).
2. Under Actions, enable workflows and run **Daily data refresh** once by hand to check it works.

## Notes and limits

* `yfinance` is an unofficial Yahoo Finance client. It can break or get rate limited. For anything production grade, swap `fetch_prices.py` to an official API such as Polygon.io, Tiingo, or Alpha Vantage.
* `data/sample_nov2026.csv` holds closes taken from news coverage. The Nov 24 and Nov 25 closes are derived from the reported daily percentage moves.
* `data/events.csv` is maintained by hand. Add a row whenever a news event explains a big move.
* This is a data project, not investment advice.
