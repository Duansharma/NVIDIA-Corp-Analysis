"""Daily closes for a stock and its comparison set (benchmarks and peers from config.yaml).

Usage:
    python src/market_data.py --ticker NVDA     # saves the ticker's market_closes.csv
"""

import argparse
import time
from pathlib import Path

import pandas as pd

import config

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


def fetch_closes(start: str, end: str | None = None, tickers: list[str] | None = None) -> pd.DataFrame:
    """Download one ticker at a time. Parallel multi ticker downloads can lock yfinance's cache
    ('database is locked') and silently return an empty column."""
    import yfinance as yf

    tickers = tickers or config.get().market_tickers
    stock = tickers[0]
    series = {t: _download_one(yf, t, start, end) for t in tickers}
    missing = [t for t, s in series.items() if s.empty]
    if stock in missing:
        raise SystemExit(f"No data returned for {stock}. Yahoo may be rate limiting; try again later.")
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


def save_closes(closes: pd.DataFrame, cfg=None) -> pd.DataFrame:
    """Upsert into the warehouse, then write the ticker's CSV view from the full table."""
    import warehouse
    cfg = cfg or config.get()
    # Rounded so Yahoo's tiny daily revisions to adjusted prices don't rewrite unchanged rows
    warehouse.upsert("market_closes", warehouse.closes_long(closes.round(4)))
    full = warehouse.closes_wide(tickers=cfg.market_tickers)
    cfg.ensure_dirs()
    full.round(4).to_csv(cfg.path("market_closes.csv"))
    return full


def load_closes(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, index_col="date", parse_dates=True).sort_index()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ticker")
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    args = p.parse_args()
    cfg = config.get(args.ticker)
    closes = save_closes(fetch_closes(args.start or config.settings()["history_start"], args.end,
                                      cfg.market_tickers), cfg)
    print(f"Saved {len(closes)} days x {len(closes.columns)} tickers to {cfg.path('market_closes.csv')}")


if __name__ == "__main__":
    main()
