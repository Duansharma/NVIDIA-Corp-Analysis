"""Daily closes for NVDA and its comparison set, shared by compare.py, event_study.py and run_month.py.

Benchmarks: SMH (semiconductor ETF), QQQ (Nasdaq 100), SPY (S&P 500).
Peers: AMD, AVGO (Broadcom).

Usage:
    python src/market_data.py --start 2025-01-01     # saves data/market_closes.csv
"""

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLOSES_CSV = ROOT / "data" / "market_closes.csv"

STOCK = "NVDA"
BENCHMARKS = ["SMH", "QQQ", "SPY"]
PEERS = ["AMD", "AVGO"]
TICKERS = [STOCK] + BENCHMARKS + PEERS


def fetch_closes(start: str, end: str | None = None, tickers: list[str] = TICKERS) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(tickers, start=start, end=end, interval="1d",
                      auto_adjust=True, progress=False, group_by="column")
    if raw.empty:
        raise SystemExit("No data returned. Yahoo may be rate limiting; try again later.")
    closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": tickers[0]})
    closes = closes[[t for t in tickers if t in closes.columns]]
    closes.index.name = "date"
    # Drop days where any close is missing, such as a bar whose close isn't final yet
    return closes.dropna(how="any")


def load_closes(path: Path = CLOSES_CSV) -> pd.DataFrame:
    return pd.read_csv(path, index_col="date", parse_dates=True).sort_index()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", default="2024-10-01")
    p.add_argument("--end", default=None)
    p.add_argument("--out", default=str(CLOSES_CSV))
    args = p.parse_args()
    closes = fetch_closes(args.start, args.end)
    closes.round(4).to_csv(args.out)
    print(f"Saved {len(closes)} days x {len(closes.columns)} tickers to {args.out}")


if __name__ == "__main__":
    main()
