import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import analytics
import fetch_filings
import quality

# ---------------------------------------------------------------- drawdowns


def series(values, start="2026-01-02"):
    return pd.Series(values, index=quality.sessions(start, "2026-12-31")[: len(values)], dtype=float)


def test_drawdown_episodes_with_known_answers():
    #            0    1    2   3    4    5    6   7
    s = series([100, 110, 99, 105, 111, 120, 96, 100])
    dd = analytics.drawdowns(s, 10)
    assert len(dd) == 2
    first, second = dd.iloc[0], dd.iloc[1]
    assert (first.peak_close, first.trough_close, first.depth_pct) == (110, 99, -10.0)
    assert (first.days_to_trough, first.days_to_recover, first.total_days, first.status) == (1, 2, 3, "recovered")
    assert first.recovery_date == s.index[4].date().isoformat()
    assert (second.peak_close, second.depth_pct, second.status) == (120, -20.0, "open")
    assert pd.isna(second.days_to_recover) and second.total_days == 2


def test_shallow_dips_are_left_out():
    dd = analytics.drawdowns(series([100, 91, 100, 92, 101]), 10)
    assert dd.empty


def test_new_low_extends_the_trough_not_a_new_episode():
    dd = analytics.drawdowns(series([100, 85, 90, 70, 80, 101]), 10)
    assert len(dd) == 1 and dd.iloc[0].depth_pct == -30.0 and dd.iloc[0].days_to_trough == 3


# ---------------------------------------------------------------- volatility regimes


def regime_prices(vols_by_month, partial_last=False, seed=0):
    """Daily closes on NYSE days where each month's daily return volatility is set."""
    np.random.default_rng(seed)
    closes, price = [], 100.0
    months = pd.period_range("2025-01", periods=len(vols_by_month), freq="M")
    for m, vol in zip(months, vols_by_month, strict=True):
        days = quality.sessions(m.start_time.normalize(), m.end_time.normalize())
        if partial_last and m == months[-1]:
            days = days[:5]
        # alternating up and down days: the month's daily volatility is exactly `vol`
        r = np.resize([vol, -vol], len(days)) + 0.002
        for d, x in zip(days, r, strict=True):
            price *= 1 + x
            closes.append((d, price))
    return pd.Series(dict(closes))


def test_regimes_follow_volatility():
    vols = [0.01, 0.04, 0.02, 0.01, 0.04, 0.02, 0.01, 0.04, 0.02, 0.01, 0.04, 0.02, 0.01]
    reg, cuts = analytics.volatility_regimes(regime_prices(vols), (33.3, 66.7))
    expected = {0.01: "calm", 0.02: "normal", 0.04: "stressed"}
    # the first month is dropped (no prior close for its return)
    assert reg["regime"].tolist() == [expected[v] for v in vols[1:]]
    assert cuts["calm_below"] < cuts["stressed_above"]
    assert (reg["realized_vol_annual_pct"].between(10, 80)).all()


def test_next_month_return_is_the_following_month():
    reg, _ = analytics.volatility_regimes(regime_prices([0.01, 0.02, 0.04, 0.01, 0.02, 0.04]))
    assert reg["next_1m_return_pct"].iloc[0] == pytest.approx(reg["return_pct"].iloc[1])
    r = reg["return_pct"] / 100
    three = ((1 + r.iloc[1]) * (1 + r.iloc[2]) * (1 + r.iloc[3]) - 1) * 100
    assert reg["next_3m_return_pct"].iloc[0] == pytest.approx(three, abs=0.02)


def test_unfinished_month_is_marked_and_not_used_as_an_outcome():
    reg, _ = analytics.volatility_regimes(regime_prices([0.01, 0.02, 0.04, 0.01, 0.02], partial_last=True))
    assert not reg["complete"].iloc[-1] and reg["complete"].iloc[:-1].all()
    assert pd.isna(reg["next_1m_return_pct"].iloc[-2])  # its next month is still in progress
    summary = analytics.regime_summary(reg)
    assert summary["months"].sum() == len(reg) - 1


# ---------------------------------------------------------------- earnings reactions


def earnings_world(seed=5):
    rng = np.random.default_rng(seed)
    days = quality.sessions("2024-01-02", "2026-12-04")
    sec = rng.normal(0, 0.01, len(days))
    stock = 1.5 * sec + rng.normal(0, 0.006, len(days))
    jumps = {}
    for when in ["2025-02-26", "2025-05-28", "2025-08-27", "2025-11-19", "2026-02-25"]:  # released after close
        p = days.searchsorted(pd.Timestamp(when), side="right")
        stock[p] += 0.08
        jumps[when] = days[p]
    closes = pd.DataFrame({"NVDA": 100 * np.cumprod(1 + stock), "SMH": 100 * np.cumprod(1 + sec)}, index=days)
    filings = pd.DataFrame(
        [{"filing_date": w, "accepted_time_et": "16:20:00", "after_close": True, "items": "2.02,9.01"} for w in jumps]
        + [
            {"filing_date": "2025-06-30", "accepted_time_et": "16:05:00", "after_close": True, "items": "5.02"},
            {"filing_date": "2026-05-27", "accepted_time_et": "08:00:00", "after_close": False, "items": "2.02"},
        ]
    )
    return closes, filings, jumps


def test_earnings_reactions_use_the_next_session_and_find_the_jump():
    closes, filings, jumps = earnings_world()
    er = analytics.earnings_reactions(closes, filings, "SMH", ["2.02"]).set_index("filing_date")
    assert len(er) == 6  # the 5.02 filing is not earnings
    for when, day0 in jumps.items():
        row = er.loc[when]
        assert row["day0"] == day0.date().isoformat()
        assert row["mm_car_1d_pct"] == pytest.approx(8.0, abs=2.0) and row["mm_sig_1d"]
        assert row["mm_beta"] == pytest.approx(1.5, abs=0.15)
    pre_market = er.loc["2026-05-27"]
    assert pre_market["day0"] == "2026-05-27"  # before the open: same day
    assert not pre_market["mm_sig_1d"]


def test_earnings_summary_groups():
    closes, filings, _ = earnings_world()
    er = analytics.earnings_reactions(closes, filings, "SMH", ["2.02"])
    s = analytics.earnings_summary(er, recent=4).set_index("group")
    assert s.loc["all", "releases"] == 6 and s.loc["last 4", "releases"] == 4
    assert s.loc["all", "significant_1d"] == 5


# ---------------------------------------------------------------- supporting changes


def test_edgar_older_pages_are_fetched_back_to_since(monkeypatch):
    main = {
        "name": "NVIDIA CORP",
        "filings": {
            "recent": {"form": ["8-K"], "filingDate": ["2026-11-17"], "items": ["2.02"]},
            "files": [
                {"name": "CIK0001045810-submissions-001.json", "filingFrom": "2019-01-01", "filingTo": "2022-12-31"},
                {"name": "CIK0001045810-submissions-002.json", "filingFrom": "2010-01-01", "filingTo": "2016-12-31"},
            ],
        },
    }
    page1 = {"form": ["8-K", "4"], "filingDate": ["2021-08-18", "2021-08-01"], "items": ["2.02", ""]}
    fetched = []

    def fake_get(url, user_agent):
        fetched.append(url.rsplit("/", 1)[-1])
        return {"CIK0001045810.json": main, "CIK0001045810-submissions-001.json": page1}[url.rsplit("/", 1)[-1]]

    monkeypatch.setattr(fetch_filings, "_get_json", fake_get)
    monkeypatch.setattr(fetch_filings.time, "sleep", lambda s: None)
    data = fetch_filings.get_submissions("0001045810", "Test test@example.com", since="2018-01-01")
    assert fetched == ["CIK0001045810.json", "CIK0001045810-submissions-001.json"]  # 2016 page skipped
    assert data["filings"]["recent"]["filingDate"] == ["2026-11-17", "2021-08-18", "2021-08-01"]
    assert data["filings"]["recent"]["items"] == ["2.02", "2.02", ""]


def test_earnings_filings_explain_big_moves_in_quality():
    events = pd.DataFrame(columns=["date", "short"])
    filings = pd.DataFrame(
        [{"filing_date": "2023-05-24", "items": "2.02,9.01"}, {"filing_date": "2023-06-01", "items": "5.07"}]
    )
    merged = quality.with_earnings(events, filings)
    assert merged["date"].dt.date.astype(str).tolist() == ["2023-05-24"]


def test_earnings_from_events_for_a_foreign_filer():
    from analytics import earnings_dates, earnings_from_events

    events = pd.DataFrame(
        {
            "date": ["2026-04-16", "2026-05-01", "2026-07-16"],
            "short": ["Earnings", "Deal", "earnings"],
            "after_close": [False, False, False],
        }
    )
    got = earnings_dates(earnings_from_events(events, ["2.02"]), ["2.02"])
    assert got["filing_date"].dt.strftime("%Y-%m-%d").tolist() == ["2026-04-16", "2026-07-16"]
    assert earnings_from_events(events.iloc[0:0], ["2.02"]).empty
