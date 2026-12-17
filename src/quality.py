"""Data quality checks that run before anything is saved.

Checks, per ticker:
    duplicate_dates     the same date appears twice
    missing_sessions    an NYSE trading day between the first and last date has no row
    extra_dates         a row on a day the NYSE was closed (weekend or holiday)
    bad_bar             close missing, zero or negative, or high/low inconsistent with open/close
    stale_close         the same close for 3 or more sessions in a row (a frozen feed)
    stale_feed          the latest row is more than 2 sessions behind the last completed session
    unfinished_session  a row for a session that hasn't closed yet (Yahoo fills the close with the
                        live price during market hours)
    possible_split      a day's move matches a common split ratio (2:1, 3:1, 4:1, 10:1 or reverse)
    spike_reversal      a 20%+ move that fully reverses the next day (a classic bad tick)
    outlier_move        a move over 10 robust standard deviations with no event on record and no
                        matching move in the sector (SMH); an error for the stock, a warning for
                        benchmarks and peers, which have no event log
    source_mismatch     the stock's close in market_closes and adj_close in prices disagree by over 1%

Severity "error" stops the workflow; "warning" is reported but doesn't block.

Usage:
    python src/quality.py --ticker AMD    # check the warehouse, write the ticker's quality_report.{json,md}
    python src/quality.py --no-stale      # skip the stale feed check (for historical data)
Exit code 1 when any error is found.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import config

REPORT_JSON = config.get().path("quality_report.json")  # default ticker; main() uses the ticker's own
REPORT_MD = config.get().path("quality_report.md")

# Thresholds come from config.yaml (thresholds.quality)
SPLIT_RATIOS = [2, 3, 4, 5, 10, 1 / 2, 1 / 3, 1 / 4, 1 / 5, 1 / 10]
SPLIT_TOLERANCE = config.quality_threshold("split_tolerance")
SPIKE_MOVE = config.quality_threshold("spike_move")
OUTLIER_Z = config.quality_threshold("outlier_z")
OUTLIER_MIN_MOVE = config.quality_threshold("outlier_min_move")
STALE_RUN = config.quality_threshold("stale_run")
STALE_SESSIONS = config.quality_threshold("stale_sessions")
SOURCE_TOLERANCE = config.quality_threshold("source_tolerance")


@dataclass
class Issue:
    check: str
    severity: str
    ticker: str
    date: str
    detail: str


@lru_cache(maxsize=1)
def _calendar():
    import exchange_calendars as xc

    return xc.get_calendar("XNYS")


def sessions(start, end) -> pd.DatetimeIndex:
    """NYSE trading days between two dates, inclusive."""
    cal = _calendar()
    start = max(pd.Timestamp(start), cal.first_session)
    end = min(pd.Timestamp(end), cal.last_session)
    return cal.sessions_in_range(start, end).tz_localize(None) if start <= end else pd.DatetimeIndex([])


def last_completed_session(now: datetime | None = None) -> pd.Timestamp:
    """The most recent session whose close has passed."""
    cal = _calendar()
    ts = pd.Timestamp(now or datetime.now(UTC))
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    today_ny = ts.tz_convert("America/New_York").tz_localize(None).normalize()
    session = cal.date_to_session(min(today_ny, cal.last_session), direction="previous")
    if cal.session_close(session) > ts:
        session = cal.previous_session(session)
    return pd.Timestamp(session).tz_localize(None) if pd.Timestamp(session).tzinfo else pd.Timestamp(session)


def completed_only(df: pd.DataFrame, now: datetime | None = None) -> pd.DataFrame:
    """Drop rows for sessions that haven't closed yet."""
    if df.empty:
        return df
    last_done = last_completed_session(now)
    idx = pd.DatetimeIndex(pd.to_datetime(df.index))
    dropped = idx[idx > last_done]
    if len(dropped):
        print(f"Skipping {len(dropped)} unfinished session(s): {', '.join(_date(d) for d in dropped)}")
    return df[(idx <= last_done)]


def _date(d) -> str:
    return pd.Timestamp(d).date().isoformat()


def check_series(
    close: pd.Series,
    ticker: str,
    ohlc: pd.DataFrame | None = None,
    sector: pd.Series | None = None,
    event_dates: set | None = None,
    now: datetime | None = None,
    check_stale_feed: bool = True,
    strict_outliers: bool = True,
) -> list[Issue]:
    """Run every single ticker check on a daily close series (index = dates).
    strict_outliers: an unexplained outlier is an error (for the stock, which has an event log);
    otherwise it is a warning (benchmarks and peers, which don't)."""
    issues: list[Issue] = []
    idx = pd.DatetimeIndex(pd.to_datetime(close.index))

    for d in idx[idx.duplicated()].unique():
        issues.append(Issue("duplicate_dates", "error", ticker, _date(d), "date appears more than once"))
    close = close[~idx.duplicated(keep="last")]
    close.index = pd.DatetimeIndex(pd.to_datetime(close.index))
    close = close.sort_index()
    if close.empty:
        return [*issues, Issue("bad_bar", "error", ticker, "", "no rows")]

    expected = sessions(close.index[0], close.index[-1])
    for d in expected.difference(close.index):
        issues.append(Issue("missing_sessions", "error", ticker, _date(d), "NYSE trading day with no row"))
    for d in close.index.difference(expected):
        issues.append(Issue("extra_dates", "error", ticker, _date(d), "row on a day the NYSE was closed"))

    bad = close.isna() | (close <= 0)
    for d in close.index[bad]:
        issues.append(Issue("bad_bar", "error", ticker, _date(d), f"close is {close[d]}"))
    if ohlc is not None and not ohlc.empty:
        o = ohlc.copy()
        o.index = pd.DatetimeIndex(pd.to_datetime(o.index))
        o = o[~o.index.duplicated(keep="last")]
        lo_bad = o["low"] > o[["open", "close"]].min(axis=1) + 1e-6
        hi_bad = o["high"] < o[["open", "close"]].max(axis=1) - 1e-6
        for d in o.index[lo_bad | hi_bad]:
            issues.append(
                Issue(
                    "bad_bar",
                    "error",
                    ticker,
                    _date(d),
                    f"high {o.at[d, 'high']} / low {o.at[d, 'low']} outside open {o.at[d, 'open']} / close {o.at[d, 'close']}",
                )
            )

    valid = close[~bad]
    same = valid.diff().eq(0)
    run_id = (~same).cumsum()
    runs = same.groupby(run_id).sum()
    for rid, length in runs.items():
        if length + 1 >= STALE_RUN:
            first = valid.index[run_id == rid][0]
            issues.append(
                Issue(
                    "stale_close",
                    "error",
                    ticker,
                    _date(first),
                    f"close stuck at {valid[first]} for {int(length) + 1} sessions",
                )
            )

    last_done = last_completed_session(now)
    for d in close.index[close.index > last_done]:
        issues.append(
            Issue(
                "unfinished_session",
                "error",
                ticker,
                _date(d),
                f"session hasn't closed yet (last completed session is {_date(last_done)}); the close is a live price",
            )
        )
    if check_stale_feed:
        behind = len(sessions(close.index[-1], last_done)) - 1
        if behind > STALE_SESSIONS:
            issues.append(
                Issue(
                    "stale_feed",
                    "error",
                    ticker,
                    _date(close.index[-1]),
                    f"latest row is {behind} sessions behind {_date(last_done)}",
                )
            )

    ret = valid.pct_change().dropna()
    ratio = 1 + ret
    for d, r in ratio.items():
        for s in SPLIT_RATIOS:
            if abs(r / s - 1) < SPLIT_TOLERANCE:
                issues.append(
                    Issue(
                        "possible_split",
                        "error",
                        ticker,
                        _date(d),
                        f"close changed by a factor of {r:.3f}, close to a {s:g} split; prices may be unadjusted",
                    )
                )
                break

    for i in range(1, len(ret)):
        a, b = ret.iloc[i - 1], ret.iloc[i]
        if (
            abs(a) >= SPIKE_MOVE
            and abs(b) >= SPIKE_MOVE * 0.8
            and np.sign(a) != np.sign(b)
            and abs((1 + a) * (1 + b) - 1) < 0.05
        ):
            issues.append(
                Issue(
                    "spike_reversal",
                    "error",
                    ticker,
                    _date(ret.index[i - 1]),
                    f"{a:+.1%} then {b:+.1%} the next day, likely a bad print",
                )
            )

    # Robust spread from the previous 60 sessions (at least 20): median and median absolute deviation
    # of the same window, so the check works once 20 sessions exist
    window = ret.rolling(60, min_periods=20)
    med = window.median().shift(1)
    mad = window.apply(lambda x: np.median(np.abs(x - np.median(x))), raw=True).shift(1)
    z = (ret - med) / (1.4826 * mad)
    sector_ret = sector.pct_change() if sector is not None else None
    for d in z.index[(z.abs() > OUTLIER_Z) & (ret.abs() > OUTLIER_MIN_MOVE)]:
        near_event = event_dates and any(abs((pd.Timestamp(e) - d).days) <= 3 for e in event_dates)
        sector_move = sector_ret.get(d, np.nan) if sector_ret is not None else np.nan
        sector_explains = pd.notna(sector_move) and abs(sector_move) > abs(ret[d]) / 3
        if near_event or sector_explains:
            reason = "event on record" if near_event else f"sector moved {sector_move:+.1%}"
            issues.append(
                Issue("outlier_move", "warning", ticker, _date(d), f"{ret[d]:+.1%} (z {z[d]:.0f}), explained: {reason}")
            )
        else:
            issues.append(
                Issue(
                    "outlier_move",
                    "error" if strict_outliers else "warning",
                    ticker,
                    _date(d),
                    f"{ret[d]:+.1%} (z {z[d]:.0f}) with no event on record and no sector move; "
                    "add it to the ticker's events file (config.yaml) if it is real",
                )
            )
    return issues


def check_sources(prices: pd.DataFrame, closes: pd.DataFrame, ticker: str) -> list[Issue]:
    """Compare the two independent downloads of the stock's adjusted close."""
    if prices.empty or closes.empty or ticker not in closes:
        return []
    a = prices["adj_close"].copy()
    a.index = pd.DatetimeIndex(pd.to_datetime(a.index))
    b = closes[ticker].copy()
    b.index = pd.DatetimeIndex(pd.to_datetime(b.index))
    both = pd.concat([a, b], axis=1, keys=["prices", "closes"], sort=True).dropna()
    # Adjusted prices are rescaled when a dividend goes ex; compare day to day changes, not levels
    gap = (both["prices"].pct_change() - both["closes"].pct_change()).abs()
    return [
        Issue(
            "source_mismatch",
            "error",
            ticker,
            _date(d),
            f"daily return differs by {gap[d]:.2%} between prices and market_closes",
        )
        for d in gap.index[gap > SOURCE_TOLERANCE]
    ]


def acknowledge(issues: list[Issue], acknowledged: list[dict]) -> list[Issue]:
    """Downgrade errors that config.yaml lists as checked and known (a quirk in the source data that
    can't be fixed there) to warnings, keeping the note so the report still shows them."""
    out = []
    for i in issues:
        match = next(
            (
                a
                for a in acknowledged
                if a.get("check") == i.check
                and str(a.get("date")) == i.date
                and i.ticker.split(" ")[0] == str(a.get("ticker", "")).upper()
            ),
            None,
        )
        if match and i.severity == "error":
            i = Issue(i.check, "warning", i.ticker, i.date, f"{i.detail} (acknowledged: {match.get('note', '')})")
        out.append(i)
    return out


def run_checks(
    prices: pd.DataFrame,
    closes: pd.DataFrame,
    events: pd.DataFrame | None = None,
    stock: str | None = None,
    sector: str | None = None,
    now: datetime | None = None,
    check_stale_feed: bool = True,
) -> list[Issue]:
    """stock defaults to the first column of closes; sector to the stock's sector in config.yaml."""
    stock = stock or (closes.columns[0] if not closes.empty else config.get().symbol)
    if sector is None:
        tickers = config.settings()["tickers"]
        sector = tickers[stock]["sector"] if stock in tickers else config.get().sector
    event_dates = set(pd.to_datetime(events["date"])) if events is not None and not events.empty else set()
    issues: list[Issue] = []
    if not prices.empty:
        ohlc_cols = ["open", "high", "low", "close"]
        ohlc = prices[ohlc_cols] if all(c in prices for c in ohlc_cols) else None
        issues += check_series(
            prices["close"],
            stock,
            ohlc=ohlc,
            sector=closes.get(sector) if not closes.empty else None,
            event_dates=event_dates,
            now=now,
            check_stale_feed=check_stale_feed,
        )
    for t in closes.columns:
        issues += check_series(
            closes[t].dropna(),
            f"{t} (market_closes)",
            sector=closes[sector] if t != sector and sector in closes else None,
            event_dates=event_dates if t == stock else set(),
            now=now,
            check_stale_feed=check_stale_feed,
            strict_outliers=(t == stock),
        )
    issues += check_sources(prices, closes, stock)
    return acknowledge(issues, config.settings().get("acknowledged_data_issues") or [])


def write_report(
    issues: list[Issue], json_path: Path = REPORT_JSON, md_path: Path = REPORT_MD, tables: dict | None = None
) -> dict:
    errors = [i for i in issues if i.severity == "error"]
    warnings = [i for i in issues if i.severity == "warning"]
    status = "fail" if errors else "pass"
    report = {
        "status": status,
        "errors": len(errors),
        "warnings": len(warnings),
        "tables": tables or {},
        "issues": [asdict(i) for i in issues],
    }
    json_path.write_text(json.dumps(report, indent=2) + "\n")

    lines = [
        "# Data quality report",
        "",
        f"**Status: {status.upper()}** ({len(errors)} errors, {len(warnings)} warnings)",
        "",
    ]
    if tables:
        lines += ["| Table | Rows | First | Last |", "|---|---|---|---|"]
        lines += [f"| {t} | {v['rows']} | {v['first']} | {v['last']} |" for t, v in tables.items()]
        lines.append("")
    if issues:
        lines += ["| Severity | Check | Ticker | Date | Detail |", "|---|---|---|---|---|"]
        lines += [
            f"| {i.severity} | {i.check} | {i.ticker} | {i.date} | {i.detail} |"
            for i in sorted(issues, key=lambda i: (i.severity != "error", i.check, i.date))
        ]
    else:
        lines.append("All checks passed.")
    md_path.write_text("\n".join(lines) + "\n")
    return report


def with_earnings(events: pd.DataFrame, filings: pd.DataFrame) -> pd.DataFrame:
    """Earnings releases explain big moves too: add each earnings 8-K's date to the event dates."""
    if filings is None or filings.empty or "items" not in filings:
        return events
    earn = filings[filings["items"].fillna("").astype(str).str.contains(r"\b2\.02\b", regex=True)]
    extra = pd.DataFrame({"date": pd.to_datetime(earn["filing_date"]), "short": "Earnings release"})
    base = events[["date", "short"]] if not events.empty else pd.DataFrame(columns=["date", "short"])
    return pd.concat([base.assign(date=pd.to_datetime(base["date"])), extra], ignore_index=True)


def run(cfg, check_stale_feed: bool = True) -> dict:
    import warehouse

    prices = warehouse.prices_wide(cfg.symbol)
    closes = warehouse.closes_wide(tickers=cfg.market_tickers)
    events = with_earnings(
        warehouse.read("events", "ticker = ?", [cfg.symbol]), warehouse.read("filings", "ticker = ?", [cfg.symbol])
    )
    issues = run_checks(prices, closes, events, stock=cfg.symbol, sector=cfg.sector, check_stale_feed=check_stale_feed)
    tables = {}
    for name, df in [("prices", prices), ("market_closes", closes)]:
        if not df.empty:
            tables[name] = {"rows": len(df), "first": _date(df.index[0]), "last": _date(df.index[-1])}
    cfg.ensure_dirs()
    return write_report(issues, cfg.path("quality_report.json"), cfg.path("quality_report.md"), tables)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ticker")
    p.add_argument("--no-stale", action="store_true", help="Skip the stale feed check")
    args = p.parse_args()
    cfg = config.get(args.ticker)
    report = run(cfg, check_stale_feed=not args.no_stale)
    print(cfg.path("quality_report.md").read_text())
    raise SystemExit(1 if report["status"] == "fail" else 0)


if __name__ == "__main__":
    main()
