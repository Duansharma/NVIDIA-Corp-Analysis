"""Run the analysis for any month (or a range of months) and store the results.

Each month gets its own folder, and one summary row per month is kept in a master table:

    data/months/2026-11/prices.csv      daily OHLCV for the month
    data/months/2026-11/analysis.csv    daily % change, drawdown, volatility
    data/months/2026-11/big_moves.csv   days with |move| >= threshold, matched to events
    data/months/2026-11/chart.png       price and daily % chart with events marked
    data/months/2026-11/summary.json    the month's headline numbers
    data/monthly_summary.csv            one row per ticker and month (rerunning a month replaces its row)

Usage:
    python src/run_month.py --month 2026-11
    python src/run_month.py --month current          # month to date
    python src/run_month.py --month previous         # last full month
    python src/run_month.py --from 2025-01 --to 2026-11
    python src/run_month.py --month 2026-11 --prices-file data/sample_nov2026.csv   # offline
"""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import add_metrics, big_moves, load_events, plot

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SUMMARY_CSV = DATA / "monthly_summary.csv"
# Extra calendar days fetched before the month: gives the prior close for day 1's % change
# and enough history to warm up the 20 day volatility.
WARMUP_DAYS = 45


def parse_month(value: str, today: date | None = None) -> pd.Period:
    today = today or date.today()
    if value == "current":
        return pd.Period(today, freq="M")
    if value == "previous":
        return pd.Period(today, freq="M") - 1
    return pd.Period(value, freq="M")


def month_range(start: pd.Period, end: pd.Period) -> list[pd.Period]:
    if end < start:
        raise SystemExit(f"--to ({end}) is before --from ({start})")
    return list(pd.period_range(start, end, freq="M"))


def load_prices(prices_file: str | None, ticker: str, start: date, end: date) -> pd.DataFrame:
    if prices_file:
        return pd.read_csv(prices_file, index_col="date", parse_dates=True).sort_index()
    from fetch_prices import fetch_prices  # imported here so offline runs don't need yfinance
    return fetch_prices(ticker, start.isoformat(), end.isoformat())


def summarize(month: pd.Period, ticker: str, full: pd.DataFrame, view: pd.DataFrame,
              threshold: float, today: date) -> dict:
    before = full.loc[: month.start_time - pd.Timedelta(days=1), "close"]
    start_price = float(before.iloc[-1]) if not before.empty else float(view["close"].iloc[0])
    end_price = float(view["close"].iloc[-1])
    month_high = view["close"].cummax()
    max_dd = float(((view["close"] / month_high - 1) * 100).min())
    pct = view["daily_pct"].dropna()
    rets = pct / 100

    return {
        "ticker": ticker,
        "month": str(month),
        "complete": bool(month.end_time.date() < today),
        "trading_days": int(len(view)),
        "start_price": round(start_price, 2),
        "end_price": round(end_price, 2),
        "month_return_pct": round((end_price / start_price - 1) * 100, 2),
        "high_close": round(float(view["close"].max()), 2),
        "low_close": round(float(view["close"].min()), 2),
        "max_drawdown_pct": round(max_dd, 2),
        "best_day": str(pct.idxmax().date()) if not pct.empty else None,
        "best_day_pct": round(float(pct.max()), 2) if not pct.empty else None,
        "worst_day": str(pct.idxmin().date()) if not pct.empty else None,
        "worst_day_pct": round(float(pct.min()), 2) if not pct.empty else None,
        "avg_abs_daily_move_pct": round(float(pct.abs().mean()), 2) if not pct.empty else None,
        "realized_vol_annual_pct": round(float(rets.std() * np.sqrt(252) * 100), 1)
        if rets.size > 1 else None,
        "big_move_days": int((pct.abs() >= threshold).sum()),
        "total_volume": int(view["volume"].sum()) if "volume" in view and view["volume"].notna().any() else None,
    }


def upsert_summary(row: dict, path: Path = SUMMARY_CSV) -> pd.DataFrame:
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path, dtype={"month": str})
        old = old[~((old["ticker"] == row["ticker"]) & (old["month"] == row["month"]))]
        new = pd.concat([old, new], ignore_index=True)
    new = new.sort_values(["ticker", "month"]).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    return new


def run_month(month: pd.Period, ticker: str, prices: pd.DataFrame, events: pd.DataFrame | None,
              threshold: float, out_root: Path = DATA, today: date | None = None) -> dict | None:
    today = today or date.today()
    full = add_metrics(prices.dropna(subset=["close"]).loc[: month.end_time])
    view = full.loc[month.start_time: month.end_time]
    if view.empty:
        print(f"{ticker} {month}: no trading days in the data, skipped")
        return None

    folder = out_root / "months" / str(month) if ticker == "NVDA" else out_root / "months" / ticker / str(month)
    folder.mkdir(parents=True, exist_ok=True)
    price_cols = [c for c in ["open", "high", "low", "close", "adj_close", "volume"] if c in view]
    view[price_cols].to_csv(folder / "prices.csv")
    view.to_csv(folder / "analysis.csv")
    big_moves(view, events, threshold).to_csv(folder / "big_moves.csv")
    plot(view, events, folder / "chart.png", f"{ticker} {month.strftime('%B %Y')}: daily close and daily % change")

    row = summarize(month, ticker, full, view, threshold, today)
    (folder / "summary.json").write_text(json.dumps(row, indent=2) + "\n")
    upsert_summary(row, out_root / "monthly_summary.csv")
    status = "" if row["complete"] else " (month to date)"
    print(f"{ticker} {month}{status}: {row['month_return_pct']:+.2f}%, "
          f"{row['big_move_days']} big move days, saved to {folder}")
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--month", help="YYYY-MM, 'current' or 'previous'")
    p.add_argument("--from", dest="start", help="First month of a range, YYYY-MM")
    p.add_argument("--to", dest="end", help="Last month of a range, YYYY-MM (default: current)")
    p.add_argument("--ticker", default="NVDA")
    p.add_argument("--threshold", type=float, default=5.0, help="Big move cutoff in percent")
    p.add_argument("--prices-file", help="Use a local CSV instead of downloading")
    p.add_argument("--events", default=str(DATA / "events.csv"))
    args = p.parse_args()

    today = date.today()
    if args.month:
        months = [parse_month(args.month, today)]
    elif args.start:
        months = month_range(parse_month(args.start, today), parse_month(args.end or "current", today))
    else:
        p.error("give --month or --from")

    # One download covers the whole range, so backfills don't hit the data source once per month
    fetch_start = months[0].start_time.date() - timedelta(days=WARMUP_DAYS)
    fetch_end = min(months[-1].end_time.date(), today) + timedelta(days=1)
    prices = load_prices(args.prices_file, args.ticker, fetch_start, fetch_end)
    events = load_events(Path(args.events)) if args.ticker == "NVDA" else None

    for m in months:
        run_month(m, args.ticker, prices, events, args.threshold, today=today)
    print(f"Summary table: {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
