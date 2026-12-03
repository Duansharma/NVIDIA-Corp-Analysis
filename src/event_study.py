"""Event study: how NVDA reacted to each event, and how much of that was NVDA specific.

For every row in data/events.csv (and every 8-K in data/filings.csv, if present):
    day 0 is the first trading day on or after the event date, or the next trading day
    when the event's after_close column is true (earnings, late announcements). For 8-Ks,
    after_close comes from EDGAR's acceptance time (at or after 4:00 PM Eastern).
    Filings whose day 0 matches a news event are flagged in same_day_as_news.
    returns are measured from the close before day 0 to the close of day 0, day +3 and day +10
    abnormal return = NVDA return minus the benchmark's return over the same window
    (market adjusted model, against SMH for the chip sector and QQQ for the Nasdaq)

Writes data/event_study.csv and charts/event_study.png.

Usage:
    python src/event_study.py
    python src/event_study.py --closes-file data/market_closes.csv
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from market_data import STOCK, fetch_closes, load_closes, save_closes

ROOT = Path(__file__).resolve().parents[1]
HORIZONS = [0, 3, 10]
BENCHES = ["SMH", "QQQ"]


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


def event_study(closes: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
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
            nvda = window_return(closes[STOCK], pos0 - 1, pos0 + h)
            row[f"nvda_{h}d_pct"] = nvda
            for b in [b for b in BENCHES if b in closes]:
                row[f"abn_vs_{b}_{h}d_pct"] = nvda - window_return(closes[b], pos0 - 1, pos0 + h)
        out.append(row)
    df = pd.DataFrame(out)
    if df.empty:
        return df
    news_days = set(df.loc[df["kind"] == "news", "day0"])
    df["same_day_as_news"] = (df["kind"] == "filing") & df["day0"].isin(news_days)
    num = df.select_dtypes("number").columns
    df[num] = df[num].round(2)
    return df


def plot(study: pd.DataFrame, out: Path) -> None:
    news = study[study["kind"] == "news"] if "kind" in study else study
    if news.empty:
        return
    labels = [f"{d}\n{l}" for d, l in zip(news["day0"], news["label"])]
    x = np.arange(len(news))
    width = 0.27
    fig, ax = plt.subplots(figsize=(max(8, len(news) * 1.3), 5))
    series = [("nvda_0d_pct", "NVDA day 0", "#2a6fdb"),
              ("abn_vs_SMH_0d_pct", "Abnormal vs SMH, day 0", "#f0ad4e"),
              ("abn_vs_SMH_3d_pct", "Abnormal vs SMH, days 0 to 3", "#d9534f")]
    for i, (col, name, color) in enumerate(series):
        if col in news:
            ax.bar(x + (i - 1) * width, news[col].fillna(0), width, label=name, color=color)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("Return (%)")
    ax.set_title("NVDA event study: raw and sector adjusted reaction")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--closes-file", help="Use saved closes instead of downloading")
    p.add_argument("--start", default="2024-10-01")
    p.add_argument("--events", default=str(ROOT / "data" / "events.csv"))
    p.add_argument("--filings", default=str(ROOT / "data" / "filings.csv"))
    args = p.parse_args()

    closes = load_closes(Path(args.closes_file)) if args.closes_file else save_closes(fetch_closes(args.start))
    events = load_event_list(Path(args.events), Path(args.filings))
    study = event_study(closes, events)

    import warehouse
    warehouse.sync_events(Path(args.events), STOCK)
    warehouse.replace("event_study", study, STOCK)
    warehouse.export_csvs()  # event_study.csv is written from the table
    plot(study, ROOT / "charts" / "event_study.png")

    cols = ["day0", "label"] + [c for c in study.columns if c.endswith("_pct") and ("_0d" in c or "SMH_3d" in c)]
    print(study[cols].to_string(index=False))


if __name__ == "__main__":
    main()
