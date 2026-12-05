"""Event study: how a stock reacted to each event, and how much of that was specific to it.

For every row in the ticker's events file (and every 8-K in its filings.csv, if present):
    day 0 is the first trading day on or after the event date, or the next trading day
    when the event's after_close column is true (earnings, late announcements). For 8-Ks,
    after_close comes from EDGAR's acceptance time (at or after 4:00 PM Eastern).
    Filings whose day 0 matches a news event are flagged in same_day_as_news.
    returns are measured from the close before day 0 to the close of day 0, day +3 and day +10
    abnormal return = the stock's return minus the benchmark's return over the same window
    (market adjusted model, against each of event_benchmarks in config.yaml)

The stock is the first column of the closes table. Writes event_study.csv and event_study.png
to the ticker's data_dir and charts_dir.

Usage:
    python src/event_study.py --ticker AMD
    python src/event_study.py --closes-file data/market_closes.csv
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
from schema import HORIZONS

BENCHES = list(config.settings()["event_benchmarks"])


def load_event_list(events_csv: Path, filings_csv: Path | None = None) -> pd.DataFrame:
    rows = []
    if events_csv.exists():
        ev = pd.read_csv(events_csv, parse_dates=["date"])
        for _, r in ev.iterrows():
            after = str(r.get("after_close", "")).strip().lower() in ("true", "1", "yes")
            rows.append({"date": r["date"], "label": r["short"], "detail": r["event"],
                         "kind": "news", "source": r.get("source", ""), "after_close": after})
    if filings_csv is not None and filings_csv.exists():
        fl = pd.read_csv(filings_csv, parse_dates=["filing_date"])
        for _, r in fl.iterrows():
            names = r.get("item_names")
            label = names if isinstance(names, str) and names else f"{r['form']} {r.get('items', '')}".strip()
            after = str(r.get("after_close", "")).strip().lower() in ("true", "1", "yes")
            rows.append({"date": r["filing_date"], "label": f"8-K: {label}" if r["form"] == "8-K" else label,
                         "detail": f"{r['form']} items {r.get('items', '')}", "kind": "filing",
                         "source": r.get("url", ""), "after_close": after})
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True) if rows else pd.DataFrame(
        columns=["date", "label", "detail", "kind", "source", "after_close"])


def window_return(closes: pd.Series, start_pos: int, end_pos: int) -> float:
    if start_pos < 0 or end_pos >= len(closes):
        return float("nan")
    return float((closes.iloc[end_pos] / closes.iloc[start_pos] - 1) * 100)


def event_study(closes: pd.DataFrame, events: pd.DataFrame, benches: list[str] | None = None) -> pd.DataFrame:
    stock = closes.columns[0]
    benches = benches or BENCHES
    dates = closes.index
    out = []
    for _, ev in events.iterrows():
        side = "right" if bool(ev.get("after_close", False)) else "left"
        pos0 = int(dates.searchsorted(ev["date"], side=side))
        if pos0 >= len(dates):
            continue  # event is after the last trading day in the data
        row = {"event_date": ev["date"].date(), "day0": dates[pos0].date(), "label": ev["label"],
               "kind": ev["kind"], "detail": ev["detail"], "source": ev["source"]}
        for h in HORIZONS:
            ret = window_return(closes[stock], pos0 - 1, pos0 + h)
            row[f"stock_{h}d_pct"] = ret
            for b in [b for b in benches if b in closes and b != stock]:
                row[f"abn_vs_{b}_{h}d_pct"] = ret - window_return(closes[b], pos0 - 1, pos0 + h)
        out.append(row)
    df = pd.DataFrame(out)
    if df.empty:
        return df
    news_days = set(df.loc[df["kind"] == "news", "day0"])
    df["same_day_as_news"] = (df["kind"] == "filing") & df["day0"].isin(news_days)
    num = df.select_dtypes("number").columns
    df[num] = df[num].round(2)
    return df


def plot(study: pd.DataFrame, out: Path, symbol: str = "Stock", sector: str = "SMH") -> None:
    news = study[study["kind"] == "news"] if "kind" in study else study
    if news.empty:
        return
    labels = [f"{d}\n{l}" for d, l in zip(news["day0"], news["label"])]
    x = np.arange(len(news))
    width = 0.27
    fig, ax = plt.subplots(figsize=(max(8, len(news) * 1.3), 5))
    series = [("stock_0d_pct", f"{symbol} day 0", "#2a6fdb"),
              (f"abn_vs_{sector}_0d_pct", f"Abnormal vs {sector}, day 0", "#f0ad4e"),
              (f"abn_vs_{sector}_3d_pct", f"Abnormal vs {sector}, days 0 to 3", "#d9534f")]
    for i, (col, name, color) in enumerate(series):
        if col in news:
            ax.bar(x + (i - 1) * width, news[col].fillna(0), width, label=name, color=color)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("Return (%)")
    ax.set_title(f"{symbol} event study: raw and sector adjusted reaction")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def run(cfg, closes: pd.DataFrame) -> pd.DataFrame:
    import warehouse
    closes = closes[[t for t in cfg.market_tickers if t in closes.columns]]
    study = event_study(closes, load_event_list(cfg.events, cfg.path("filings.csv")))
    warehouse.sync_events(cfg)
    warehouse.replace("event_study", study, cfg.symbol)
    warehouse.export_csvs(cfg)  # event_study.csv is written from the table
    plot(study, cfg.chart("event_study.png"), cfg.symbol, cfg.sector)
    return study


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
    study = run(cfg, closes)
    if not study.empty:
        cols = ["day0", "label"] + [c for c in study.columns if c.endswith("_pct") and "_0d" in c]
        print(study[cols].to_string(index=False))


if __name__ == "__main__":
    main()
