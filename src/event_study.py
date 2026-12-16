"""Event study: how a stock reacted to each event, and how much of that was specific to it.

For every row in the ticker's events file (and every 8-K in its filings.csv, if present):
    day 0 is the first trading day on or after the event date, or the next trading day
    when the event's after_close column is true (earnings, late announcements). For 8-Ks,
    after_close comes from EDGAR's acceptance time (at or after 4:00 PM Eastern).
    Filings whose day 0 matches a news event are flagged in same_day_as_news.
    returns are measured from the close before day 0 to the close of day 0, day +3 and day +10
    abnormal return, two ways:
      market adjusted (abn_vs_*): the stock's return minus the benchmark's over the same window,
        against each of event_benchmarks in config.yaml
      market model (mm_sector_*, mm_market_*): stock = alpha + beta x benchmark fitted on 120
        sessions ending 10 before day 0 (days around other major events left out); cumulative
        abnormal returns over [0,0], [0,3] and [0,10] with t statistics and a 5% significance flag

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
            rows.append(
                {
                    "date": r["date"],
                    "label": r["short"],
                    "detail": r["event"],
                    "kind": "news",
                    "source": r.get("source", ""),
                    "after_close": after,
                }
            )
    if filings_csv is not None and filings_csv.exists():
        fl = pd.read_csv(filings_csv, parse_dates=["filing_date"])
        for _, r in fl.iterrows():
            names = r.get("item_names")
            label = names if isinstance(names, str) and names else f"{r['form']} {r.get('items', '')}".strip()
            after = str(r.get("after_close", "")).strip().lower() in ("true", "1", "yes")
            rows.append(
                {
                    "date": r["filing_date"],
                    "label": f"8-K: {label}" if r["form"] == "8-K" else label,
                    "detail": f"{r['form']} items {r.get('items', '')}",
                    "kind": "filing",
                    "source": r.get("url", ""),
                    "after_close": after,
                }
            )
    return (
        pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
        if rows
        else pd.DataFrame(columns=["date", "label", "detail", "kind", "source", "after_close"])
    )


def window_return(closes: pd.Series, start_pos: int, end_pos: int) -> float:
    if start_pos < 0 or end_pos >= len(closes):
        return float("nan")
    return float((closes.iloc[end_pos] / closes.iloc[start_pos] - 1) * 100)


def _mm_setting(name):
    return config.settings()["market_model"][name]


def _t_critical(df: int, alpha: float) -> float:
    try:
        from scipy import stats

        return float(stats.t.ppf(1 - alpha / 2, df))
    except ImportError:  # normal approximation, close for 60+ observations
        return 1.96


def market_model(
    stock_ret: np.ndarray,
    bench_ret: np.ndarray,
    pos0: int,
    excluded: set[int],
    estimation_days: int,
    gap_days: int,
    min_obs: int,
    alpha: float,
    horizons: tuple[int, ...] = HORIZONS,
) -> dict:
    """Fit stock = a + b x bench over the estimation window, then abnormal returns from day 0.

    Estimation window: the `estimation_days` sessions ending `gap_days` before day 0, minus any
    position in `excluded`. Returns alpha, beta, n and, per horizon h, the cumulative abnormal
    return over [0, h] (percent), its t statistic and a significance flag. The variance of the CAR
    includes the error from estimating alpha and beta: V = s^2 (I + X* (X'X)^-1 X*').
    """
    end = pos0 - gap_days  # exclusive
    start = end - estimation_days
    out = {"alpha_pct": np.nan, "beta": np.nan, "n": 0}
    for h in horizons:
        out.update({f"car_{h}d_pct": np.nan, f"t_{h}d": np.nan, f"sig_{h}d": False})
    if start < 1:
        return out
    idx = [
        p for p in range(start, end) if p not in excluded and np.isfinite(stock_ret[p]) and np.isfinite(bench_ret[p])
    ]
    if len(idx) < min_obs:
        return out
    X = np.column_stack([np.ones(len(idx)), bench_ret[idx]])
    y = stock_ret[idx]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    dof = len(idx) - 2
    s2 = float(resid @ resid / dof)
    xtx_inv = np.linalg.inv(X.T @ X)
    crit = _t_critical(dof, alpha)
    out.update({"alpha_pct": float(coef[0] * 100), "beta": float(coef[1]), "n": len(idx)})
    for h in horizons:
        window = range(pos0, pos0 + h + 1)
        if window[-1] >= len(stock_ret):
            continue  # not enough days after the event yet
        Xs = np.column_stack([np.ones(len(window)), bench_ret[list(window)]])
        ar = stock_ret[list(window)] - Xs @ coef
        car = float(ar.sum())
        var = s2 * float(np.ones(len(window)) @ (np.eye(len(window)) + Xs @ xtx_inv @ Xs.T) @ np.ones(len(window)))
        t = car / np.sqrt(var) if var > 0 else np.nan
        out.update({f"car_{h}d_pct": car * 100, f"t_{h}d": t, f"sig_{h}d": bool(abs(t) > crit)})
    return out


def _excluded_positions(dates: pd.DatetimeIndex, events: pd.DataFrame) -> list[tuple[int, set[int]]]:
    """For each event: its day 0 position and the positions around the other big events (news and
    earnings filings) that are kept out of its estimation window."""
    lo, hi = _mm_setting("exclude_window")
    pos = []
    for _, ev in events.iterrows():
        side = "right" if bool(ev.get("after_close", False)) else "left"
        pos.append(int(dates.searchsorted(ev["date"], side=side)))
    major = [
        p
        for p, (_, ev) in zip(pos, events.iterrows(), strict=True)
        if ev["kind"] == "news" or "Earnings" in str(ev["label"])
    ]
    blocked = {q for p in major for q in range(p + lo, p + hi + 1)}
    return [(p, blocked) for p in pos]


def event_study(
    closes: pd.DataFrame,
    events: pd.DataFrame,
    benches: list[str] | None = None,
    sector: str | None = None,
    market: str | None = None,
) -> pd.DataFrame:
    """The stock is the first column of closes. benches drive the market adjusted columns;
    sector and market (defaults from config.yaml) drive the market model."""
    stock = closes.columns[0]
    benches = benches or BENCHES
    tickers = config.settings()["tickers"]
    sector = sector or (tickers[stock]["sector"] if stock in tickers else benches[0])
    market = market or config.settings()["market_benchmark"]
    dates = closes.index
    rets = closes.pct_change().to_numpy()
    col = {c: i for i, c in enumerate(closes.columns)}
    mm_args = dict(
        estimation_days=_mm_setting("estimation_days"),
        gap_days=_mm_setting("gap_days"),
        min_obs=_mm_setting("min_obs"),
        alpha=_mm_setting("significance"),
    )
    positions = _excluded_positions(dates, events) if not events.empty else []
    out = []
    for (_, ev), (pos0, blocked) in zip(events.iterrows(), positions, strict=True):
        if pos0 >= len(dates):
            continue  # event is after the last trading day in the data
        row = {
            "event_date": ev["date"].date(),
            "day0": dates[pos0].date(),
            "label": ev["label"],
            "kind": ev["kind"],
            "detail": ev["detail"],
            "source": ev["source"],
        }
        for h in HORIZONS:
            ret = window_return(closes[stock], pos0 - 1, pos0 + h)
            row[f"stock_{h}d_pct"] = ret
            for b in [b for b in benches if b in closes and b != stock]:
                row[f"abn_vs_{b}_{h}d_pct"] = ret - window_return(closes[b], pos0 - 1, pos0 + h)
        own = set(range(pos0 + _mm_setting("exclude_window")[0], pos0 + _mm_setting("exclude_window")[1] + 1))
        for key, bench in (("sector", sector), ("market", market)):
            if bench not in col or bench == stock:
                continue
            fit = market_model(rets[:, col[stock]], rets[:, col[bench]], pos0, blocked - own, **mm_args)
            row.update({f"mm_{key}_{k}": v for k, v in fit.items()})
        out.append(row)
    df = pd.DataFrame(out)
    if df.empty:
        return df
    news_days = set(df.loc[df["kind"] == "news", "day0"])
    df["same_day_as_news"] = (df["kind"] == "filing") & df["day0"].isin(news_days)
    num = [c for c in df.select_dtypes("number").columns if not c.endswith("_n")]
    df[num] = df[num].round(2)
    for c in [c for c in df.columns if c.startswith("mm_") and c.endswith("_n")]:
        df[c] = df[c].astype("Int64")
    return df


def plot(study: pd.DataFrame, out: Path, symbol: str = "Stock", sector: str = "SMH") -> None:
    """Raw day 0 move next to the market model abnormal return vs the sector for [0,0] and [0,3].
    Significant abnormal returns are solid with a star; the rest are faded."""
    news = study[study["kind"] == "news"] if "kind" in study else study
    if news.empty:
        return
    labels = [f"{d}\n{lab}" for d, lab in zip(news["day0"], news["label"], strict=True)]
    x = np.arange(len(news))
    width = 0.27
    fig, ax = plt.subplots(figsize=(max(8, len(news) * 1.4), 5.5))
    ax.bar(x - width, news["stock_0d_pct"].fillna(0), width, label=f"{symbol} day 0 (raw)", color="#2a6fdb")
    for offset, h, color, name in [(0, 0, "#f0ad4e", "day 0"), (width, 3, "#d9534f", "days 0 to 3")]:
        car_col, sig_col = f"mm_sector_car_{h}d_pct", f"mm_sector_sig_{h}d"
        if car_col not in news:
            continue
        car = news[car_col].astype(float)
        sig = news[sig_col].fillna(False).astype(bool) if sig_col in news else pd.Series(False, index=news.index)
        for xi, val, s in zip(x + offset, car, sig, strict=True):
            if np.isnan(val):
                continue
            ax.bar(xi, val, width, color=color, alpha=1.0 if s else 0.3, edgecolor=color, hatch=None if s else "//")
            if s:
                ax.annotate(
                    "*", (xi, val), ha="center", va="bottom" if val >= 0 else "top", fontsize=14, fontweight="bold"
                )
        ax.bar(np.nan, np.nan, width, color=color, label=f"Abnormal vs {sector}, {name} (market model)")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("Return (%)")
    ax.set_title(f"{symbol} event study  (* significant at 5%; faded = not significant)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def run(cfg, closes: pd.DataFrame) -> pd.DataFrame:
    import warehouse

    closes = closes[[t for t in cfg.market_tickers if t in closes.columns]]
    study = event_study(
        closes, load_event_list(cfg.events, cfg.path("filings.csv")), sector=cfg.sector, market=cfg.market_benchmark
    )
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
