"""Compute daily moves, drawdown and volatility, flag big days, and chart them with events.

Reads data/prices.csv (from fetch_prices.py) and data/events.csv (hand curated).
Writes data/analysis.csv, data/big_moves.csv and charts/nvda.png.

Usage:
    python src/analyze.py --threshold 5
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def add_metrics(prices: pd.DataFrame, vol_window: int = 20) -> pd.DataFrame:
    df = prices.copy().sort_index()
    df["daily_pct"] = df["close"].pct_change() * 100
    df["running_high"] = df["close"].cummax()
    df["drawdown_pct"] = (df["close"] / df["running_high"] - 1) * 100
    # Annualized rolling volatility of daily returns
    df["vol_annual_pct"] = df["close"].pct_change().rolling(vol_window).std() * np.sqrt(252) * 100
    return df


def big_moves(df: pd.DataFrame, events: pd.DataFrame | None, threshold: float) -> pd.DataFrame:
    cols = [c for c in ["close", "daily_pct", "volume"] if c in df.columns]
    moves = df.loc[df["daily_pct"].abs() >= threshold, cols].copy()
    if events is not None and not events.empty:
        moves = moves.join(events.set_index("date")[["event"]], how="left")
    return moves


def plot(df: pd.DataFrame, events: pd.DataFrame | None, out: Path, title: str) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(df.index, df["close"], color="#2a6fdb", linewidth=1.8)
    ax1.set_ylabel("Close (USD)")
    ax1.set_title(title)
    ax1.grid(alpha=0.3)
    if events is not None:
        for _, row in events.iterrows():
            if row["date"] in df.index:
                y = df.loc[row["date"], "close"]
                ax1.scatter(row["date"], y, color="#d9534f", zorder=3, s=18)
                ax1.annotate(row["short"], (row["date"], y), xytext=(4, 6),
                             textcoords="offset points", fontsize=7)
    colors = np.where(df["daily_pct"] >= 0, "#3c9d5d", "#d9534f")
    ax2.bar(df.index, df["daily_pct"], color=colors)
    ax2.axhline(0, color="black", linewidth=0.6)
    ax2.set_ylabel("Daily %")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def load_events(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    ev = pd.read_csv(path, parse_dates=["date"])
    return ev


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prices", default=str(ROOT / "data" / "prices.csv"))
    p.add_argument("--events", default=str(ROOT / "data" / "events.csv"))
    p.add_argument("--threshold", type=float, default=5.0, help="Flag days with |move| >= this percent")
    p.add_argument("--since", default=None, help="Only chart from this date, YYYY-MM-DD")
    args = p.parse_args()

    prices = pd.read_csv(args.prices, index_col="date", parse_dates=True)
    events = load_events(Path(args.events))
    df = add_metrics(prices)
    view = df.loc[args.since:] if args.since else df

    df.to_csv(ROOT / "data" / "analysis.csv")
    moves = big_moves(view, events, args.threshold)
    moves.to_csv(ROOT / "data" / "big_moves.csv")
    plot(view, events, ROOT / "charts" / "nvda.png", "NVDA daily close and daily % change")

    last = df.iloc[-1]
    print(f"Last close: {last['close']:.2f} ({df.index[-1].date()})")
    print(f"Drawdown from high: {last['drawdown_pct']:.1f}%")
    vol = last["vol_annual_pct"]
    print("20 day annualized volatility: " + ("not enough data" if pd.isna(vol) else f"{vol:.0f}%"))
    print(f"\nDays with |move| >= {args.threshold}%:")
    print(moves.round(2).to_string())


if __name__ == "__main__":
    main()
