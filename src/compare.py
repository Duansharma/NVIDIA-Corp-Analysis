"""Relative performance: how a stock moves against the market, its sector and its peers.

Writes, in the ticker's data_dir and charts_dir from config.yaml:
    relative_performance.csv   daily returns, rolling beta and correlation vs the market and sector
                               benchmarks, and each ticker's growth of 100 since the start
    monthly_vs_peers.csv       monthly return of every ticker, plus the stock minus sector and market
    relative_performance.png

The stock is the first column of the closes table.

Usage:
    python src/compare.py --ticker AMD            # downloads, then saves the ticker's market_closes.csv
    python src/compare.py --closes-file data/market_closes.csv
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from market_data import fetch_closes, load_closes, save_closes

WINDOW = config.threshold("rolling_window_days")


def beta(stock: pd.Series, bench: pd.Series) -> float:
    pair = pd.concat([stock, bench], axis=1).dropna()
    if len(pair) < 2 or pair.iloc[:, 1].var() == 0:
        return float("nan")
    return float(pair.iloc[:, 0].cov(pair.iloc[:, 1]) / pair.iloc[:, 1].var())


def relative_performance(closes: pd.DataFrame, window: int = WINDOW,
                         benches: list[str] | None = None) -> pd.DataFrame:
    if closes.empty:
        raise SystemExit("No closes to compare.")
    stock = closes.columns[0]
    benches = benches or ["SPY", "SMH"]
    rets = closes.pct_change()
    out = pd.DataFrame(index=closes.index)
    for t in closes.columns:
        out[f"{t}_ret_pct"] = rets[t] * 100
    for bench in [b for b in benches if b in closes.columns and b != stock]:
        r_s, r_b = rets[stock], rets[bench]
        out[f"beta_{window}d_vs_{bench}"] = r_s.rolling(window).cov(r_b) / r_b.rolling(window).var()
        out[f"corr_{window}d_vs_{bench}"] = r_s.rolling(window).corr(r_b)
    growth = closes / closes.iloc[0] * 100
    for t in closes.columns:
        out[f"{t}_growth_of_100"] = growth[t]
    return out.round(4)


def monthly_vs_peers(closes: pd.DataFrame, benches: list[str] | None = None) -> pd.DataFrame:
    stock = closes.columns[0]
    month_end = closes.groupby(closes.index.to_period("M")).last()
    monthly = (month_end.pct_change() * 100).dropna(how="all")
    # The first month has no prior month end in the data, so it can't have a return
    monthly.index = monthly.index.astype(str)
    monthly.index.name = "month"
    monthly.columns = [f"{c}_pct" for c in monthly.columns]
    for bench in benches or ["SMH", "SPY"]:
        if f"{bench}_pct" in monthly and bench != stock:
            monthly[f"{stock}_minus_{bench}_pct"] = monthly[f"{stock}_pct"] - monthly[f"{bench}_pct"]
    return monthly.round(2)


def summary_stats(closes: pd.DataFrame) -> dict:
    stock = closes.columns[0]
    rets = closes.pct_change().dropna()
    stats = {}
    for bench in [b for b in ["SPY", "SMH", "QQQ"] if b in rets and b != stock]:
        stats[f"beta_vs_{bench}"] = round(beta(rets[stock], rets[bench]), 2)
        stats[f"corr_vs_{bench}"] = round(float(rets[stock].corr(rets[bench])), 2)
    total = (closes.iloc[-1] / closes.iloc[0] - 1) * 100
    for t in closes.columns:
        stats[f"{t}_total_return_pct"] = round(float(total[t]), 2)
    return stats


def plot(closes: pd.DataFrame, rel: pd.DataFrame, out: Path, title: str) -> None:
    stock = closes.columns[0]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    growth = closes / closes.iloc[0] * 100
    for t in growth.columns:
        ax1.plot(growth.index, growth[t], linewidth=2.2 if t == stock else 1.1,
                 label=t, zorder=3 if t == stock else 2)
    ax1.axhline(100, color="black", linewidth=0.6)
    ax1.set_ylabel("Growth of 100")
    ax1.set_title(title)
    ax1.legend(ncol=len(growth.columns), fontsize=8, loc="upper left")
    ax1.grid(alpha=0.3)
    for bench in [c.rsplit("_vs_", 1)[1] for c in rel.columns if c.startswith(f"corr_{WINDOW}d_vs_")]:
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


def run(cfg, closes: pd.DataFrame) -> dict:
    closes = closes[[t for t in cfg.market_tickers if t in closes.columns]]
    benches = [cfg.market_benchmark, cfg.sector]
    rel = relative_performance(closes, benches=benches)
    cfg.ensure_dirs()
    rel.to_csv(cfg.path("relative_performance.csv"))
    monthly = monthly_vs_peers(closes, benches=[cfg.sector, cfg.market_benchmark])
    monthly.to_csv(cfg.path("monthly_vs_peers.csv"))
    plot(closes, rel, cfg.chart("relative_performance.png"), f"{cfg.symbol} vs benchmarks and peers")
    return summary_stats(closes)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ticker")
    p.add_argument("--closes-file", help="Use saved closes instead of downloading")
    p.add_argument("--start", default=None)
    args = p.parse_args()
    cfg = config.get(args.ticker)

    if args.closes_file:
        closes = load_closes(Path(args.closes_file))
    else:
        start = args.start or config.settings()["history_start"]
        closes = save_closes(fetch_closes(start, tickers=cfg.market_tickers), cfg)

    stats = run(cfg, closes)
    print(f"{cfg.symbol}: {closes.index[0].date()} to {closes.index[-1].date()}")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
