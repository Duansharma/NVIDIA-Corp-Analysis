"""Daily closes for NVDA and its comparison set, shared by compare.py, event_study.py and run_month.py.

Benchmarks: SMH (semiconductor ETF), QQQ (Nasdaq 100), SPY (S&P 500).
Peers: AMD, AVGO (Broadcom).

Usage:
    python src/market_data.py --start 2025-01-01     # saves data/market_closes.csv
"""

import argparse
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLOSES_CSV = ROOT / "data" / "market_closes.csv"

STOCK = "NVDA"
BENCHMARKS = ["SMH", "QQQ", "SPY"]
PEERS = ["AMD", "AVGO"]
TICKERS = [STOCK] + BENCHMARKS + PEERS


def _download_one(yf, ticker: str, start: str, end: str | None, attempts: int = 3) -> pd.Series:
    for i in range(attempts):
        df = yf.download(ticker, start=start, end=end, interval="1d", auto_adjust=True,
                         progress=False, threads=False)
        if not df.empty:
            close = df["Close"]
            if isinstance(close, pd.DataFrame):  # MultiIndex columns in recent yfinance
                close = close.iloc[:, 0]
            close = close.dropna()
            if not close.empty:
                return close.rename(ticker)
        time.sleep(2 * (i + 1))
    return pd.Series(dtype=float, name=ticker)


def fetch_closes(start: str, end: str | None = None, tickers: list[str] = TICKERS) -> pd.DataFrame:
    """Download one ticker at a time. Parallel multi ticker downloads can lock yfinance's cache
    ('database is locked') and silently return an empty column."""
    import yfinance as yf

    series = {t: _download_one(yf, t, start, end) for t in tickers}
    missing = [t for t, s in series.items() if s.empty]
    if STOCK in missing:
        raise SystemExit(f"No data returned for {STOCK}. Yahoo may be rate limiting; try again later.")
    if missing:
        print(f"Warning: no data for {', '.join(missing)}; continuing without them")
    closes = pd.concat([s for s in series.values() if not s.empty], axis=1)
    closes.index = pd.to_datetime(closes.index).tz_localize(None)
    closes.index.name = "date"
    # Drop days where any close is missing, and today's bar while the market is still open
    from quality import completed_only
    closes = completed_only(closes.dropna(how="any"))
    if closes.empty:
        raise SystemExit("Downloaded closes don't share any complete trading days.")
    return closes


def save_closes(closes: pd.DataFrame, csv_path: Path = CLOSES_CSV) -> pd.DataFrame:
    """Upsert into the warehouse, then write the CSV view from the full table."""
    import warehouse
    # Rounded so Yahoo's tiny daily revisions to adjusted prices don't rewrite unchanged rows
    warehouse.upsert("market_closes", warehouse.closes_long(closes.round(4)))
    full = warehouse.closes_wide(tickers=TICKERS)
    full.round(4).to_csv(csv_path)
    return full


def load_closes(path: Path = CLOSES_CSV) -> pd.DataFrame:
    return pd.read_csv(path, index_col="date", parse_dates=True).sort_index()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", default="2024-10-01")
    p.add_argument("--end", default=None)
    p.add_argument("--out", default=str(CLOSES_CSV))
    args = p.parse_args()
    closes = save_closes(fetch_closes(args.start, args.end), Path(args.out))
    print(f"Saved {len(closes)} days x {len(closes.columns)} tickers to {args.out}")


if __name__ == "__main__":
    main()
