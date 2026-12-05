"""Download a ticker's daily price history into the warehouse and its prices.csv.

Usage:
    python src/fetch_prices.py                  # default ticker from config.yaml
    python src/fetch_prices.py --ticker AMD --start 2026-01-01
"""

import argparse
from pathlib import Path

import pandas as pd

import config


def fetch_prices(ticker: str, start: str, end: str | None = None) -> pd.DataFrame:
    import yfinance as yf  # imported here so the rest of the pipeline works offline
    df = yf.download(ticker, start=start, end=end, interval="1d",
                     auto_adjust=False, progress=False)
    if df.empty:
        raise SystemExit(f"No data returned for {ticker}. Yahoo may be rate limiting; try again later.")
    # yfinance returns MultiIndex columns for a single ticker in recent versions
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower).rename(columns={"adj close": "adj_close"})
    df.index.name = "date"
    # During market hours Yahoo returns today's bar with the live price as its close
    from quality import completed_only
    df = completed_only(df)
    # Yahoo sometimes returns today's bar before the close is final; skip it until it is
    df = df.dropna(subset=["close"])
    return df[["open", "high", "low", "close", "adj_close", "volume"]]


def run(cfg, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    import warehouse
    df = fetch_prices(cfg.symbol, start or config.settings()["prices_start"], end)
    rows = df.reset_index()
    rows["date"] = pd.to_datetime(rows["date"]).dt.date
    # Yahoo recomputes adjusted prices slightly every day; 4 decimals stops that noise from
    # rewriting hundreds of unchanged rows on each run
    price_cols = ["open", "high", "low", "close", "adj_close"]
    rows[price_cols] = rows[price_cols].round(4)
    warehouse.upsert("prices", rows.assign(ticker=cfg.symbol))
    cfg.ensure_dirs()
    full = warehouse.prices_wide(cfg.symbol)
    full.to_csv(cfg.path("prices.csv"))  # CSV view of the warehouse table
    return full


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ticker")
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None, help="Exclusive end date, YYYY-MM-DD")
    args = p.parse_args()
    cfg = config.get(args.ticker)
    df = run(cfg, args.start, args.end)
    print(f"Saved {len(df)} rows for {cfg.symbol} to {cfg.path('prices.csv')} "
          f"(last close {df['close'].iloc[-1]:.2f} on {df.index[-1].date()})")


if __name__ == "__main__":
    main()
