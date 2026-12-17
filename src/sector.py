"""Did NVIDIA's moves spread to the rest of the chip sector? A one month comparison of every ticker
in config.yaml against NVDA.

For the month (default: the last complete one) and every stock in config.yaml:
    month_return_pct          close to close over the month, adjusted closes
    vs_sector_pct             minus SMH over the same days, in percentage points
    vs_anchor_pct             minus NVDA
    corr_month / corr_before  correlation of daily returns with NVDA in the month, and over the
                              250 sessions before it; a jump means the stocks moved together more
    beta_to_anchor            daily return sensitivity to NVDA within the month
    max_drawdown_pct          deepest fall from the month's running high

On each of NVIDIA's event days in the month (its event log plus earnings 8-Ks, day 0 being the
next session for after close news), every stock's raw move and its move minus SMH. SMH holds about
a fifth NVDA, so "minus SMH" understates spillover a little on NVIDIA's own days; the raw move and
the market (SPY) move are shown next to it.

Writes the sector_comparison and sector_event_moves tables, data/sector/<month>_*.csv and
charts/sector_<month>.png.

Usage:
    python src/sector.py [--month 2026-11] [--anchor NVDA]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "sector"
CHART_DIR = ROOT / "charts"
BEFORE_SESSIONS = 250


def _ret(closes: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Return from the last close before start to the last close on or before end, in percent."""
    s = closes.dropna()
    before = s[s.index < start]
    inside = s[(s.index >= start) & (s.index <= end)]
    if inside.empty:
        return np.nan
    base = before.iloc[-1] if len(before) else inside.iloc[0]
    return (inside.iloc[-1] / base - 1) * 100


def compare_month(closes: pd.DataFrame, month: str, anchor: str, sector: str, stocks: list[str]) -> pd.DataFrame:
    p = pd.Period(month, "M")
    start, end = p.start_time.normalize(), p.end_time.normalize()
    rets = closes.pct_change()
    in_month = (rets.index >= start) & (rets.index <= end)
    before = rets[rets.index < start].tail(BEFORE_SESSIONS)
    sector_ret = _ret(closes[sector], start, end)
    anchor_ret = _ret(closes[anchor], start, end)
    rows = []
    for t in stocks:
        if t not in closes or closes[t].loc[start:end].dropna().empty:
            continue
        r = _ret(closes[t], start, end)
        m = rets.loc[in_month, [t, anchor]].dropna()
        b = before[[t, anchor]].dropna()
        path = closes[t].loc[start:end].dropna()
        rows.append(
            {
                "month": month,
                "ticker": t,
                "month_return_pct": r,
                "vs_sector_pct": r - sector_ret,
                "vs_anchor_pct": r - anchor_ret if t != anchor else 0.0,
                "corr_month": m[t].corr(m[anchor]) if t != anchor and len(m) > 2 else np.nan,
                "corr_before": b[t].corr(b[anchor]) if t != anchor and len(b) > 2 else np.nan,
                "beta_to_anchor": (m[t].cov(m[anchor]) / m[anchor].var()) if t != anchor and len(m) > 2 else np.nan,
                "max_drawdown_pct": float((path / path.cummax() - 1).min() * 100),
            }
        )
    out = pd.DataFrame(rows)
    out["sector_return_pct"] = sector_ret
    return out


def event_moves(
    closes: pd.DataFrame, events: pd.DataFrame, month: str, sector: str, market: str, stocks: list[str]
) -> pd.DataFrame:
    """Each stock's day 0 move on the anchor's event days in the month: raw and minus the sector."""
    p = pd.Period(month, "M")
    rets = closes.pct_change() * 100
    dates = rets.index
    rows = []
    for ev in events.itertuples():
        d = pd.Timestamp(ev.date)
        side = "right" if bool(ev.after_close) else "left"
        pos = dates.searchsorted(d, side=side)
        if pos >= len(dates) or pos == 0:
            continue
        day0 = dates[pos]
        if day0.to_period("M") != p:
            continue
        for t in stocks:
            if t not in rets or np.isnan(rets[t].iloc[pos]):
                continue
            rows.append(
                {
                    "month": month,
                    "event_date": d.date().isoformat(),
                    "day0": day0.date().isoformat(),
                    "event": ev.label,
                    "ticker": t,
                    "move_pct": rets[t].iloc[pos],
                    "abnormal_vs_sector_pct": rets[t].iloc[pos] - rets[sector].iloc[pos],
                    "sector_move_pct": rets[sector].iloc[pos],
                    "market_move_pct": rets[market].iloc[pos] if market in rets else np.nan,
                }
            )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    # an earnings or executive 8-K on the same day as a logged event is the same news: keep the log's label
    out["_filing"] = out["event"].astype(str).str.startswith("8-K")
    logged = set(out.loc[~out["_filing"], "day0"])
    out = out[~(out["_filing"] & out["day0"].isin(logged))]
    return out.drop(columns="_filing").drop_duplicates(["day0", "ticker"]).reset_index(drop=True)


def spillover_summary(moves: pd.DataFrame, anchor: str) -> pd.DataFrame:
    """Per peer: how often it moved the same way as the anchor on the anchor's event days, and the
    average move as a share of the anchor's (raw and minus sector)."""
    if moves.empty:
        return pd.DataFrame()
    wide = moves.pivot_table(index="day0", columns="ticker", values="move_pct")
    abn = moves.pivot_table(index="day0", columns="ticker", values="abnormal_vs_sector_pct")
    a = wide[anchor]
    rows = []
    for t in wide.columns.drop(anchor):
        same = (np.sign(wide[t]) == np.sign(a)).mean() * 100
        rows.append(
            {
                "ticker": t,
                "event_days": int(wide[t].notna().sum()),
                "same_direction_pct": same,
                "avg_move_pct": wide[t].mean(),
                "avg_abnormal_pct": abn[t].mean(),
                "move_per_anchor_point": (wide[t] * np.sign(a)).sum() / a.abs().sum(),
            }
        )
    return pd.DataFrame(rows)


def plot(comp: pd.DataFrame, moves: pd.DataFrame, out: Path, month: str, anchor: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = comp.sort_values("month_return_pct")
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.6]}, constrained_layout=True
    )
    colors = ["#ec4647" if t == anchor else "#257de0" for t in c["ticker"]]
    ax1.barh(c["ticker"], c["month_return_pct"], color=colors, height=0.6)
    ax1.axvline(c["sector_return_pct"].iloc[0], color="#555", ls="--", lw=1)
    ax1.text(c["sector_return_pct"].iloc[0], -0.75, " SMH", color="#555", va="center", fontsize=9)
    for y, v in enumerate(c["month_return_pct"]):
        ax1.text(v, y, f" {v:+.1f}%", va="center", ha="left" if v >= 0 else "right", fontsize=9)
    ax1.axvline(0, color="#999", lw=0.8)
    lo, hi = min(c["month_return_pct"].min(), 0), max(c["month_return_pct"].max(), 0)
    pad = (hi - lo) * 0.25
    ax1.set_xlim(lo - pad, hi + pad)
    ax1.set_ylim(-1.2, len(c) - 0.5)
    ax1.set_title(f"Return in {month}")
    ax1.set_xlabel("%")
    for side in ("top", "right"):
        ax1.spines[side].set_visible(False)

    if not moves.empty:
        h = moves.pivot_table(index=["day0", "event"], columns="ticker", values="move_pct")
        order = [anchor, *[t for t in c["ticker"][::-1] if t != anchor]]
        h = h[[t for t in order if t in h]]
        lim = np.nanmax(np.abs(h.to_numpy()))
        im = ax2.imshow(h.to_numpy(), cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
        ax2.set_xticks(range(len(h.columns)), h.columns)
        ax2.set_yticks(range(len(h)), [f"{d[5:]}  {e[:34]}" for d, e in h.index], fontsize=8)
        for (i, j), v in np.ndenumerate(h.to_numpy()):
            if not np.isnan(v):
                ax2.text(
                    j,
                    i,
                    f"{v:+.1f}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if abs(v) > lim * 0.6 else "#222",
                )
        ax2.set_title(f"Day 0 moves on {anchor}'s event days (%)")
        fig.colorbar(im, ax=ax2, shrink=0.8)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def last_complete_month() -> str:
    return str(pd.Timestamp.now(tz="America/New_York").to_period("M") - 1)


def run(month: str | None = None, anchor: str | None = None) -> dict:
    import warehouse
    from event_study import load_event_list

    month = month or last_complete_month()
    settings = config.settings()
    anchor_cfg = config.get(anchor or settings.get("default_ticker", "NVDA"))
    anchor = anchor_cfg.symbol
    stocks = list(settings["tickers"])
    sector, market = anchor_cfg.sector, settings.get("market_benchmark", "SPY")
    closes = warehouse.closes_wide(tickers=[*stocks, sector, market])
    missing = [t for t in stocks if t not in closes]
    if missing:
        print(f"sector: no closes yet for {', '.join(missing)}; they are left out")
    stocks = [t for t in stocks if t in closes]

    comp = compare_month(closes, month, anchor, sector, stocks)
    filings = anchor_cfg.path("filings.csv")
    events = load_event_list(anchor_cfg.events, filings if filings.exists() else None)
    moves = event_moves(closes, events, month, sector, market, stocks)
    spill = spillover_summary(moves, anchor)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    comp.round(4).to_csv(OUT_DIR / f"{month}_comparison.csv", index=False)
    moves.round(4).to_csv(OUT_DIR / f"{month}_event_moves.csv", index=False)
    spill.round(4).to_csv(OUT_DIR / f"{month}_spillover.csv", index=False)
    warehouse.delete_where("sector_comparison", "month = ?", [month])
    warehouse.upsert("sector_comparison", comp.round(4))
    warehouse.delete_where("sector_event_moves", "month = ?", [month])
    if not moves.empty:
        warehouse.upsert("sector_event_moves", moves.round(4))
    plot(comp, moves, CHART_DIR / f"sector_{month}.png", month, anchor)

    print(f"sector {month}: " + ", ".join(f"{r.ticker} {r.month_return_pct:+.1f}%" for r in comp.itertuples()))
    return {"comparison": comp, "event_moves": moves, "spillover": spill}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--month", help="YYYY-MM (default: the last complete month)")
    p.add_argument("--anchor", help="the stock whose events are compared (default: default_ticker)")
    args = p.parse_args()
    run(args.month, args.anchor)


if __name__ == "__main__":
    main()
