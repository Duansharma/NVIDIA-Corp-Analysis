import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import intraday as I
import warehouse

THU, FRI, MON = pd.Timestamp("2026-12-03"), pd.Timestamp("2026-12-04"), pd.Timestamp("2026-12-07")
WED = pd.Timestamp("2026-12-02")


def session_bars(day, interval, path, symbol="NVDA"):
    """Bars from 4:00 to 20:00 whose close follows path(hours since midnight)."""
    step = I.MINUTES[interval]
    ts = pd.date_range(day + pd.Timedelta(hours=4), day + pd.Timedelta(hours=20), freq=f"{step}min", inclusive="left")
    if interval == "60m":  # Yahoo's hourly bars start on the half hour during the session
        ts = pd.DatetimeIndex([t + pd.Timedelta(minutes=30) for t in ts])

    def bar_end(t):  # a bar that straddles the 16:00 close ends there, as Yahoo's 15:30 hourly bar does
        start = (t - day).total_seconds() / 3600
        end = start + step / 60
        return min(end, 16.0) if start < 16 else end

    close = np.array([path(bar_end(t)) for t in ts])
    frame = pd.DataFrame(
        {"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1000},
        index=ts.tz_localize(I.TZ),
    )
    return I.normalize(frame, symbol, interval)


def flat(level):
    return lambda h: level


def reaction(h):
    """Previous close 100. After hours 102, premarket 104, opens 105, 107 by 9:45, 108 by 10:30, closes 110."""
    if h <= 9.5:
        return 104.0
    if h <= 9.5 + 1 / 60:
        return 105.0
    if h <= 9.75:
        return 107.0
    if h <= 10.5:
        return 108.0
    return 110.0 if h <= 16 else 111.0


def test_interval_by_age():
    today = date(2026, 12, 18)
    assert I.interval_for(date(2026, 12, 1), today) == "1m"
    assert I.interval_for(date(2026, 11, 1), today) == "5m"
    assert I.interval_for(date(2025, 6, 1), today) == "60m"
    assert I.interval_for(date(2024, 1, 1), today) is None


def test_normalize_puts_bars_in_new_york_time_and_labels_the_session():
    b = session_bars(FRI, "1m", flat(100))
    assert b["ts"].min() == FRI + pd.Timedelta(hours=4) and b["ts"].dt.tz is None
    assert set(b["session"]) == {"pre", "regular", "post"}
    assert b[b["session"] == "regular"]["ts"].min() == FRI + pd.Timedelta(hours=9, minutes=30)
    assert (b["session_date"] == FRI).all()


def test_windows_for_same_day_and_after_close_news():
    days = pd.DatetimeIndex([WED, THU, FRI, MON])
    ev = pd.DataFrame({"date": [THU, THU], "label": ["Morning news", "Evening results"], "after_close": [False, True]})
    w = I.event_windows(ev, days).set_index("label")
    assert w.loc["Morning news", "day0"] == THU and pd.isna(w.loc["Morning news", "event_session"])
    assert w.loc["Evening results", "day0"] == FRI
    assert w.loc["Evening results", "event_session"] == THU and w.loc["Evening results", "day1"] == MON


def minute_world():
    thu = session_bars(THU, "1m", lambda h: 100.0 if h <= 16 else 102.0)
    fri = session_bars(FRI, "1m", reaction)
    w = I.event_windows(
        pd.DataFrame({"date": [THU], "label": ["Results"], "after_close": [True]}),
        pd.DatetimeIndex([WED, THU, FRI, MON]),
    )
    return w, pd.concat([thu, fri], ignore_index=True)


def test_measures_with_minute_bars():
    w, bars = minute_world()
    r = I.reactions(w, bars).iloc[0]
    assert r["interval"] == "1m" and r["prev_close"] == pytest.approx(100)
    assert r["after_hours_pct"] == pytest.approx(2.0)
    assert r["premarket_pct"] == pytest.approx(4.0)
    assert r["gap_pct"] == pytest.approx(5.0)
    assert r["first15_pct"] == pytest.approx(7.0)
    assert r["first60_pct"] == pytest.approx(8.0)
    assert r["day_pct"] == pytest.approx(10.0)
    assert r["share_15_pct"] == pytest.approx(70.0) and r["share_60_pct"] == pytest.approx(80.0)


def test_hourly_bars_give_no_15_minute_number():
    thu = session_bars(THU, "60m", flat(100.0))
    fri = session_bars(FRI, "60m", reaction)
    w = I.event_windows(
        pd.DataFrame({"date": [FRI], "label": ["News"], "after_close": [False]}), pd.DatetimeIndex([WED, THU, FRI, MON])
    )
    r = I.reactions(w, pd.concat([thu, fri])).iloc[0]
    assert r["interval"] == "60m" and np.isnan(r["first15_pct"])
    assert r["first60_pct"] == pytest.approx(8.0)  # the 9:30 to 10:30 bar
    assert r["day_pct"] == pytest.approx(10.0)


def test_previous_close_falls_back_to_daily_prices():
    fri = session_bars(FRI, "1m", reaction)
    w = I.event_windows(
        pd.DataFrame({"date": [FRI], "label": ["News"], "after_close": [False]}), pd.DatetimeIndex([WED, THU, FRI, MON])
    )
    r = I.reactions(w, fri, daily_close=pd.Series({THU: 100.0})).iloc[0]
    assert r["day_pct"] == pytest.approx(10.0)


def test_finest_interval_wins_when_a_session_has_two():
    w, bars = minute_world()
    hourly = session_bars(FRI, "60m", flat(50.0))
    r = I.reactions(w, pd.concat([bars, hourly])).iloc[0]
    assert r["interval"] == "1m" and r["day_pct"] == pytest.approx(10.0)


def test_collect_fetches_each_session_once_at_the_finest_interval(tmp_path, monkeypatch):
    monkeypatch.setattr(warehouse, "WAREHOUSE", tmp_path / "wh")

    class Cfg:
        symbol = "NVDA"

    calls = []

    def fake(symbol, session, interval):
        calls.append((session, interval))
        return session_bars(pd.Timestamp(session), interval, flat(100.0), symbol)

    days = pd.DatetimeIndex([WED, THU, FRI, MON])
    w = I.event_windows(pd.DataFrame({"date": [THU], "label": ["Results"], "after_close": [True]}), days)
    today = date(2026, 12, 18)
    I.collect(Cfg, w, today, fetch=fake)
    # the event's own session (also day 0's previous session), day 0 and the session after
    assert sorted(calls) == [(d.date(), "1m") for d in (THU, FRI, MON)]
    calls.clear()
    bars = I.collect(Cfg, w, today, fetch=fake)
    assert calls == []  # already stored at the finest interval
    assert set(bars["interval"]) == {"1m"} and bars["session_date"].nunique() == 3


def test_probe_records_errors_as_zero_bars(monkeypatch):
    monkeypatch.setattr(I.time, "sleep", lambda s: None)

    def fake(start, iv):
        if iv == "1m" and (date(2026, 12, 18) - start).days > 30:
            raise ValueError("1m data not available for startTime")
        return pd.DataFrame({"Close": [1.0, 2.0]})

    res = {(r["interval"], r["days_back"]): r for r in I.probe("NVDA", fetch=fake, today=date(2026, 12, 18))}
    assert res[("1m", 28)]["bars"] == 2 and res[("1m", 35)]["bars"] == 0
    assert "not available" in res[("1m", 35)]["note"]


def test_an_8k_on_a_logged_event_day_is_one_event():
    days = pd.DatetimeIndex([WED, THU, FRI, MON])
    ev = pd.DataFrame(
        {
            "date": [FRI, FRI, MON],
            "label": ["8-K: Earnings results", "Results", "8-K: Other event"],
            "after_close": [False] * 3,
        }
    )
    w = I.event_windows(ev, days)
    assert w["label"].tolist() == ["Results", "8-K: Other event"]
