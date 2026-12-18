"""How fast did the stock react? Intraday bars around each event, and the move in the first minutes.

Yahoo's free intraday history only goes back so far, and the finer the bars the shorter it is
(yfinance's documented limits, which --probe checks against Yahoo on every run):
    1 minute    about the last 30 days, at most 8 days per request
    5 minute    about the last 60 days
    1 hour      about the last 730 days
So for every event, the sessions around it are fetched at the finest interval still available:
the event's own session for after close news (to see the after hours move), day 0 and the session
after. Bars are kept in the intraday_bars table and never deleted, and the daily run collects new
events' windows while minute bars still exist, so minute data isn't lost when Yahoo ages it out.
Events more than 2 years old have no intraday data at all.

Per event (intraday_reactions table), measured from the previous regular session's close:
    gap_pct             the open on day 0
    first15_pct         where the stock was 15 minutes after the open (minute or 5 minute bars only)
    first60_pct         where it was after the first hour
    day_pct             the close on day 0
    share_15 / share_60 the first 15 / 60 minutes' move as a share of the day's move
    premarket_pct       the last premarket trade before the open on day 0
    after_hours_pct     for after close news, the last after hours trade on the event's own session
                        against that session's close
Prices are not adjusted for dividends; the reference close comes from the same bars, or the daily
prices table when the previous session has no bars.

Usage:
    python src/intraday.py [--ticker AMD]
    python src/intraday.py --probe        # just check what Yahoo serves right now
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import config

TZ = "America/New_York"
OPEN, CLOSE = (9, 30), (16, 0)
# finest first: interval, how many days back Yahoo serves it, minutes per bar
INTERVALS = [("1m", 29, 1), ("5m", 59, 5), ("60m", 729, 60)]
MINUTES = {name: m for name, _, m in INTERVALS}
REFETCH_DAYS = 3  # sessions this recent are fetched again in case they were partial
PROBES = [("1m", 7), ("1m", 28), ("1m", 35), ("5m", 55), ("5m", 65), ("60m", 700), ("60m", 740)]


def interval_for(session: date, today: date) -> str | None:
    """The finest interval Yahoo still has for a session, or None if it is too old."""
    age = (today - session).days
    for name, max_age, _ in INTERVALS:
        if age <= max_age:
            return name
    return None


def session_part(ts: pd.Timestamp) -> str:
    t = (ts.hour, ts.minute)
    return "pre" if t < OPEN else "post" if t >= CLOSE else "regular"


# fetching


def fetch_bars(symbol: str, session: date, interval: str) -> pd.DataFrame:
    """One session's bars, premarket to after hours, in New York time."""
    import yfinance as yf

    start = pd.Timestamp(session)
    df = yf.Ticker(symbol).history(
        start=start, end=start + timedelta(days=1), interval=interval, prepost=True, auto_adjust=False
    )
    return normalize(df, symbol, interval)


def normalize(df: pd.DataFrame, symbol: str, interval: str) -> pd.DataFrame:
    cols = ["ticker", "ts", "session_date", "interval", "session", "open", "high", "low", "close", "volume"]
    if df is None or df.empty:
        return pd.DataFrame(columns=cols)
    idx = pd.DatetimeIndex(df.index)
    idx = idx.tz_localize(TZ) if idx.tz is None else idx.tz_convert(TZ)
    out = pd.DataFrame(
        {
            "ticker": symbol,
            "ts": idx.tz_localize(None),
            "session_date": idx.tz_localize(None).normalize(),
            "interval": interval,
            "open": df["Open"].to_numpy(dtype=float),
            "high": df["High"].to_numpy(dtype=float),
            "low": df["Low"].to_numpy(dtype=float),
            "close": df["Close"].to_numpy(dtype=float),
            "volume": df["Volume"].fillna(0).astype("int64").to_numpy(),
        }
    )
    out["session"] = [session_part(t) for t in out["ts"]]
    return out[cols].dropna(subset=["close"]).reset_index(drop=True)


def probe(symbol: str, fetch=None, today: date | None = None) -> list[dict]:
    """Ask Yahoo for a few days at each interval and age, to see where its limits really are."""
    today = today or date.today()
    if fetch is None:
        import yfinance as yf

        def fetch(s, iv):
            return yf.Ticker(symbol).history(
                start=pd.Timestamp(s), end=pd.Timestamp(s) + timedelta(days=5), interval=iv, prepost=True
            )

    out = []
    for iv, back in PROBES:
        start = today - timedelta(days=back)
        try:
            df = fetch(start, iv)
            rows, note = len(df), ""
        except Exception as e:  # Yahoo answers out of range requests with an error
            rows, note = 0, f"{type(e).__name__}: {str(e)[:120]}"
        out.append({"interval": iv, "days_back": back, "bars": rows, "note": note})
        time.sleep(0.5)
    return out


# windows and measurements


def event_windows(events: pd.DataFrame, trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """Day 0, the session after, and for after close news the event's own session."""
    rows = []
    for ev in events.itertuples():
        d = pd.Timestamp(ev.date).normalize()
        after = bool(ev.after_close)
        pos = trading_days.searchsorted(d, side="right" if after else "left")
        if pos >= len(trading_days):
            continue
        day0 = trading_days[pos]
        prev = trading_days[pos - 1] if pos > 0 else pd.NaT
        nxt = trading_days[pos + 1] if pos + 1 < len(trading_days) else pd.NaT
        rows.append(
            {
                "event_date": d,
                "label": ev.label,
                "after_close": after,
                "event_session": d if after and d in trading_days else pd.NaT,
                "prev_session": prev,
                "day0": day0,
                "day1": nxt,
            }
        )
    out = pd.DataFrame(rows).drop_duplicates(["event_date", "label"])
    # an 8-K on the same day 0 as a logged event is the same news: keep the event log's label
    filing = out["label"].astype(str).str.startswith("8-K")
    logged = set(out.loc[~filing, "day0"])
    out = out[~(filing & out["day0"].isin(logged))]
    return out.drop_duplicates("day0").reset_index(drop=True)


def price_at(bars: pd.DataFrame, session: pd.Timestamp, hhmm: tuple[int, int]) -> float:
    """Last regular session close at or before a clock time: a bar counts once it has ended."""
    b = bars[(bars["session_date"] == session) & (bars["session"] == "regular")]
    if b.empty:
        return np.nan
    minutes = MINUTES[b["interval"].iloc[0]]
    cutoff = session + pd.Timedelta(hours=hhmm[0], minutes=hhmm[1])
    done = b[b["ts"] + pd.Timedelta(minutes=minutes) <= cutoff]
    return float(done["close"].iloc[-1]) if len(done) else np.nan


def regular_close(bars: pd.DataFrame, session) -> float:
    b = bars[(bars["session_date"] == session) & (bars["session"] == "regular")]
    return float(b["close"].iloc[-1]) if len(b) else np.nan


def measure(window: pd.Series, bars: pd.DataFrame, daily_close: pd.Series | None = None) -> dict:
    """The reaction metrics for one event from its bars (one interval per session)."""
    day0 = window["day0"]
    b0 = bars[bars["session_date"] == day0]
    interval = b0["interval"].iloc[0] if len(b0) else None
    prev = regular_close(bars, window["prev_session"])
    if np.isnan(prev) and daily_close is not None and window["prev_session"] in daily_close.index:
        prev = float(daily_close[window["prev_session"]])
    reg = b0[b0["session"] == "regular"]
    pre = b0[b0["session"] == "pre"]

    def pct(x: float) -> float:
        return (x / prev - 1) * 100 if prev and not np.isnan(prev) else np.nan

    gap = pct(float(reg["open"].iloc[0])) if len(reg) else np.nan
    first15 = pct(price_at(bars, day0, (9, 45))) if interval in ("1m", "5m") else np.nan
    first60 = pct(price_at(bars, day0, (10, 30)))
    day = pct(regular_close(bars, day0))
    after_hours = np.nan
    if window["after_close"] and pd.notna(window["event_session"]):
        post = bars[(bars["session_date"] == window["event_session"]) & (bars["session"] == "post")]
        base = regular_close(bars, window["event_session"])
        if len(post) and not np.isnan(base):
            after_hours = (float(post["close"].iloc[-1]) / base - 1) * 100

    def share(x: float) -> float:
        return x / day * 100 if day and not np.isnan(day) and abs(day) >= 0.5 else np.nan

    return {
        "event_date": window["event_date"],
        "label": window["label"],
        "after_close": bool(window["after_close"]),
        "day0": day0,
        "interval": interval,
        "prev_close": prev,
        "gap_pct": gap,
        "premarket_pct": pct(float(pre["close"].iloc[-1])) if len(pre) else np.nan,
        "after_hours_pct": after_hours,
        "first15_pct": first15,
        "first60_pct": first60,
        "day_pct": day,
        "share_15_pct": share(first15),
        "share_60_pct": share(first60),
    }


# the step


def collect(cfg, windows: pd.DataFrame, today: date, fetch=None) -> pd.DataFrame:
    """Fetch every window session that has no bars yet at the finest interval still available."""
    import warehouse

    fetch = fetch or fetch_bars
    have = warehouse.read("intraday_bars", "ticker = ?", [cfg.symbol])
    stored = (
        set()
        if have.empty
        else {
            (pd.Timestamp(s).date(), iv)
            for s, iv in have[["session_date", "interval"]].drop_duplicates().itertuples(index=False)
        }
    )
    sessions = sorted(
        {
            pd.Timestamp(s).date()
            for col in ("event_session", "prev_session", "day0", "day1")
            for s in windows[col].dropna()
        }
    )
    new = []
    for s in sessions:
        if s > today:
            continue
        iv = interval_for(s, today)
        if iv is None:
            continue
        finest_have = min((MINUTES[i] for d, i in stored if d == s), default=None)
        recent = (today - s).days < REFETCH_DAYS
        if finest_have is not None and finest_have <= MINUTES[iv] and not recent:
            continue
        try:
            bars = fetch(cfg.symbol, s, iv)
        except Exception as e:  # one failed session shouldn't stop the rest
            print(f"  intraday {cfg.symbol} {s} {iv}: {type(e).__name__}: {str(e)[:100]}")
            continue
        if len(bars):
            new.append(bars)
    if new:
        warehouse.upsert("intraday_bars", pd.concat(new, ignore_index=True))
    return warehouse.read("intraday_bars", "ticker = ?", [cfg.symbol])


def reactions(windows: pd.DataFrame, bars: pd.DataFrame, daily_close: pd.Series | None = None) -> pd.DataFrame:
    """Measure every event whose day 0 has bars, using one interval per session (the finest stored)."""
    if bars.empty:
        return pd.DataFrame()
    b = bars.copy()
    b["ts"] = pd.to_datetime(b["ts"])
    b["session_date"] = pd.to_datetime(b["session_date"])
    b["_m"] = b["interval"].map(MINUTES)
    finest = b.groupby("session_date")["_m"].transform("min")
    b = b[b["_m"] == finest].drop(columns="_m").sort_values("ts")
    rows = [measure(w, b, daily_close) for _, w in windows.iterrows() if (b["session_date"] == w["day0"]).any()]
    return pd.DataFrame(rows)


def plot(rx: pd.DataFrame, bars: pd.DataFrame, out: Path, symbol: str, n: int = 8) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    recent = rx.sort_values("day0").tail(n)
    b = bars.copy()
    b["ts"] = pd.to_datetime(b["ts"])
    b["session_date"] = pd.to_datetime(b["session_date"])
    fig, ax = plt.subplots(figsize=(13, 5.2))
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    for color, r in zip(palette, recent.itertuples(), strict=False):
        d = b[(b["session_date"] == r.day0) & (b["interval"] == r.interval)]
        if d.empty:
            continue
        x = (d["ts"] - r.day0).dt.total_seconds() / 3600
        y = (d["close"] / r.prev_close - 1) * 100
        style = "-" if r.interval in ("1m", "5m") else "--"
        ax.plot(
            x,
            y,
            style,
            color=color,
            lw=1.4,
            marker="o" if r.interval == "60m" else None,
            ms=3,
            label=f"{r.day0:%b %d} {r.label[:28]} ({r.interval})",
        )
    ax.axvspan(4, 9.5, color="#999", alpha=0.08)
    ax.axvspan(16, 20, color="#999", alpha=0.08)
    ax.axvline(9.5, color="#999", lw=0.8)
    ax.axvline(16, color="#999", lw=0.8)
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_xticks(
        [4, 6, 8, 9.5, 11, 12, 13, 14, 15, 16, 18, 20],
        ["4:00", "6:00", "8:00", "9:30", "11:00", "12:00", "13:00", "14:00", "15:00", "16:00", "18:00", "20:00"],
    )
    ax.set_xlim(4, 20)
    ax.set_ylabel("% from the previous close")
    ax.set_title(f"{symbol} on day 0 of recent events, premarket to after hours (shaded)")
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.grid(alpha=0.2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def run(cfg, today: date | None = None, fetch=None) -> pd.DataFrame:
    import warehouse
    from event_study import load_event_list
    from quality import sessions

    today = today or pd.Timestamp.now(tz=TZ).date()
    filings = cfg.path("filings.csv")
    events = load_event_list(cfg.events, filings if filings.exists() else None)
    if events.empty:
        print(f"{cfg.symbol}: no events, no intraday reactions")
        return pd.DataFrame()
    events = events[pd.to_datetime(events["date"]) >= pd.Timestamp(today) - pd.Timedelta(days=740)]
    trading_days = sessions(pd.Timestamp(today) - pd.Timedelta(days=760), pd.Timestamp(today) + pd.Timedelta(days=10))
    windows = event_windows(events, trading_days)
    bars = collect(cfg, windows, today, fetch)
    prices = warehouse.read("prices", "ticker = ?", [cfg.symbol])
    daily = None if prices.empty else prices.assign(date=pd.to_datetime(prices["date"])).set_index("date")["close"]
    rx = reactions(windows, bars, daily)
    num = rx.select_dtypes("number").columns
    rx[num] = rx[num].round(4)
    warehouse.replace("intraday_reactions", rx, cfg.symbol)
    if rx.empty:
        print(f"{cfg.symbol}: no intraday bars for any event yet")
        return rx
    cfg.ensure_dirs()
    rx.to_csv(cfg.path("intraday_reactions.csv"), index=False)
    plot(rx, bars, cfg.chart("intraday_reactions.png"), cfg.symbol)
    counts = rx["interval"].value_counts().to_dict()
    print(f"{cfg.symbol}: intraday reactions for {len(rx)} events ({counts}), {len(bars)} bars stored")
    return rx


def run_probe(symbol: str = "NVDA", out: Path | None = None) -> list[dict]:
    res = probe(symbol)
    for r in res:
        print(f"  probe {symbol} {r['interval']:>3} from {r['days_back']:>3} days back: {r['bars']} bars {r['note']}")
    if out:
        out.write_text(
            json.dumps({"checked": date.today().isoformat(), "symbol": symbol, "results": res}, indent=1) + "\n"
        )
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ticker")
    p.add_argument("--probe", action="store_true", help="only check how far back Yahoo serves each interval")
    args = p.parse_args()
    cfg = config.get(args.ticker)
    if args.probe:
        run_probe(cfg.symbol, cfg.path("intraday_coverage.json"))
    else:
        run(cfg)


if __name__ == "__main__":
    main()
