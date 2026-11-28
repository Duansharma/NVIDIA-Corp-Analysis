"""Relative performance: how NVDA moves against the market and its peers.

Writes:
    data/relative_performance.csv   daily returns, rolling 60 day beta and correlation vs SPY and SMH,
                                    and each ticker's growth of 100 since the start
    data/monthly_vs_peers.csv       monthly return of every ticker, plus NVDA minus SMH and minus SPY
    charts/relative_performance.png

Usage:
    python src/compare.py                       # downloads, then saves data/market_closes.csv
    python src/compare.py --closes-file data/market_closes.csv
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from market_data import CLOSES_CSV, STOCK, fetch_closes, load_closes

ROOT = Path(__file__).resolve().parents[1]
WINDOW = 60


def beta(stock: pd.Series, bench: pd.Series) -> float:
    pair = pd.concat([stock, bench], axis=1).dropna()
    if len(pair) < 2 or pair.iloc[:, 1].var() == 0:
        return float("nan")
    return float(pair.iloc[:, 0].cov(pair.iloc[:, 1]) / pair.iloc[:, 1].var())


def relative_performance(closes: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    if closes.empty:
        raise SystemExit("No closes to compare.")
    rets = closes.pct_change()
    out = pd.DataFrame(index=closes.index)
    for t in closes.columns:
        out[f"{t}_ret_pct"] = rets[t] * 100
    for bench in [b for b in ["SPY", "SMH"] if b in closes.columns]:
        r_s, r_b = rets[STOCK], rets[bench]
        out[f"beta_{window}d_vs_{bench}"] = r_s.rolling(window).cov(r_b) / r_b.rolling(window).var()
        out[f"corr_{window}d_vs_{bench}"] = r_s.rolling(window).corr(r_b)
    growth = closes / closes.iloc[0] * 100
    for t in closes.columns:
        out[f"{t}_growth_of_100"] = growth[t]
    return out.round(4)


def monthly_vs_peers(closes: pd.DataFrame) -> pd.DataFrame:
    month_end = closes.groupby(closes.index.to_period("M")).last()
    monthly = (month_end.pct_change() * 100).dropna(how="all")
    # The first month has no prior month end in the data, so it can't have a return
    monthly.index = monthly.index.astype(str)
    monthly.index.name = "month"
    monthly.columns = [f"{c}_pct" for c in monthly.columns]
    for bench in ["SMH", "SPY"]:
        if f"{bench}_pct" in monthly:
            monthly[f"{STOCK}_minus_{bench}_pct"] = monthly[f"{STOCK}_pct"] - monthly[f"{bench}_pct"]
    return monthly.round(2)


def summary_stats(closes: pd.DataFrame) -> dict:
    rets = closes.pct_change().dropna()
    stats = {}
    for bench in [b for b in ["SPY", "SMH", "QQQ"] if b in rets]:
        stats[f"beta_vs_{bench}"] = round(beta(rets[STOCK], rets[bench]), 2)
        stats[f"corr_vs_{bench}"] = round(float(rets[STOCK].corr(rets[bench])), 2)
    total = (closes.iloc[-1] / closes.iloc[0] - 1) * 100
    for t in closes.columns:
        stats[f"{t}_total_return_pct"] = round(float(total[t]), 2)
    return stats


def plot(closes: pd.DataFrame, rel: pd.DataFrame, out: Path, title: str) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    growth = closes / closes.iloc[0] * 100
    for t in growth.columns:
        ax1.plot(growth.index, growth[t], linewidth=2.2 if t == STOCK else 1.1,
                 label=t, zorder=3 if t == STOCK else 2)
    ax1.axhline(100, color="black", linewidth=0.6)
    ax1.set_ylabel("Growth of 100")
    ax1.set_title(title)
    ax1.legend(ncol=len(growth.columns), fontsize=8, loc="upper left")
    ax1.grid(alpha=0.3)
    for bench in ["SPY", "SMH"]:
        col = f"corr_{WINDOW}d_vs_{bench}"
        if col in rel:
            ax2.plot(rel.index, rel[col], label=f"vs {bench}")
    ax2.set_ylabel(f"{WINDOW}d correlation")
    ax2.set_ylim(-1, 1)
    ax2.axhline(0, color="black", linewidth=0.6)
    ax2.legend(fontsize=8, loc="lower left")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--closes-file", help="Use saved closes instead of downloading")
    p.add_argument("--start", default="2024-10-01")
    args = p.parse_args()

    if args.closes_file:
        closes = load_closes(Path(args.closes_file))
    else:
        closes = fetch_closes(args.start)
        closes.round(4).to_csv(CLOSES_CSV)

    rel = relative_performance(closes)
    rel.to_csv(ROOT / "data" / "relative_performance.csv")
    monthly = monthly_vs_peers(closes)
    monthly.to_csv(ROOT / "data" / "monthly_vs_peers.csv")
    plot(closes, rel, ROOT / "charts" / "relative_performance.png", "NVDA vs benchmarks and peers")

    stats = summary_stats(closes)
    print(f"{closes.index[0].date()} to {closes.index[-1].date()}")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print("\nLast 6 months (%):")
    print(monthly.tail(6).to_string())


if __name__ == "__main__":
    main()
