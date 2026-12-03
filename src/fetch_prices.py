"""Download daily NVDA price history and save it to data/prices.csv.

Usage:
    python src/fetch_prices.py --start 2026-10-01
    python src/fetch_prices.py --ticker AMD --start 2026-01-01 --out data/amd.csv
"""

import argparse
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]


def fetch_prices(ticker: str, start: str, end: str | None = None) -> pd.DataFrame:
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ticker", default="NVDA")
    p.add_argument("--start", default="2025-01-01")
    p.add_argument("--end", default=None, help="Exclusive end date, YYYY-MM-DD")
    p.add_argument("--out", default=str(ROOT / "data" / "prices.csv"))
    args = p.parse_args()

    df = fetch_prices(args.ticker, args.start, args.end)
    import warehouse
    rows = df.reset_index()
    rows["date"] = pd.to_datetime(rows["date"]).dt.date
    # Yahoo recomputes adjusted prices slightly every day; 4 decimals stops that noise from
    # rewriting hundreds of unchanged rows on each run
    price_cols = ["open", "high", "low", "close", "adj_close"]
    rows[price_cols] = rows[price_cols].round(4)
    warehouse.upsert("prices", rows.assign(ticker=args.ticker))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    warehouse.prices_wide(args.ticker).to_csv(out)  # CSV view of the warehouse table
    print(f"Saved {len(df)} rows for {args.ticker} to {out} (last close {df['close'].iloc[-1]:.2f} on {df.index[-1].date()})")


if __name__ == "__main__":
    main()
