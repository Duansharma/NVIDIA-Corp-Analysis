"""Each test starts from clean data on real NYSE trading days, breaks it one way, and checks that
exactly the right check fires."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import quality

NOW = pd.Timestamp("2026-11-30T22:00Z")  # after Monday's close


@pytest.fixture
def clean():
    days = quality.sessions("2026-06-01", "2026-11-30")
    rng = np.random.default_rng(3)
    sector = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, len(days))), index=days)
    stock = pd.Series(150 * np.cumprod(1 + rng.normal(0, 0.015, len(days))), index=days)
    prices = pd.DataFrame(
        {
            "open": stock * 0.995,
            "high": stock * 1.01,
            "low": stock * 0.99,
            "close": stock,
            "adj_close": stock,
            "volume": 1_000_000,
        }
    )
    closes = pd.DataFrame({"NVDA": stock, "SMH": sector})
    return prices, closes


def checks(issues, severity="error"):
    return sorted({i.check for i in issues if i.severity == severity})


def run(prices, closes, events=None, **kw):
    return quality.run_checks(prices, closes, events, now=NOW, **kw)


def test_clean_data_passes(clean):
    assert run(*clean) == []


def test_calendar_knows_holidays():
    nov = quality.sessions("2026-11-23", "2026-11-30")
    assert pd.Timestamp("2026-11-26") not in nov  # Thanksgiving
    assert pd.Timestamp("2026-11-27") in nov  # half day, still a session


def test_missing_session(clean):
    prices, closes = clean
    issues = run(prices.drop(pd.Timestamp("2026-11-24")), closes)
    assert checks(issues) == ["missing_sessions"]
    assert issues[0].date == "2026-11-24"


def test_row_on_a_holiday(clean):
    prices, closes = clean
    extra = prices.iloc[[-1]].set_axis([pd.Timestamp("2026-11-26")])
    issues = run(pd.concat([prices, extra]).sort_index(), closes)
    assert checks(issues) == ["extra_dates"]


def test_duplicate_date(clean):
    prices, closes = clean
    issues = run(pd.concat([prices, prices.iloc[[10]]]).sort_index(), closes)
    assert "duplicate_dates" in checks(issues)


def test_missing_and_negative_close(clean):
    prices, closes = clean
    broken = prices.copy()
    broken.iloc[50, broken.columns.get_loc("close")] = np.nan
    broken.iloc[60, broken.columns.get_loc("close")] = -5.0
    assert "bad_bar" in checks(run(broken, closes))


def test_high_below_close(clean):
    prices, closes = clean
    broken = prices.copy()
    broken.iloc[40, broken.columns.get_loc("high")] = broken.iloc[40]["close"] * 0.9
    assert checks(run(broken, closes)) == ["bad_bar"]


def test_frozen_close(clean):
    prices, closes = clean
    broken = prices.copy()
    broken.iloc[70:74, broken.columns.get_loc("close")] = broken.iloc[70]["close"]
    assert "stale_close" in checks(run(broken, closes))


def test_stale_feed(clean):
    prices, closes = clean
    issues = run(prices.loc[:"2026-11-20"], closes.loc[:"2026-11-20"])
    assert checks(issues) == ["stale_feed"]
    # historical runs can switch it off
    assert run(prices.loc[:"2026-11-20"], closes.loc[:"2026-11-20"], check_stale_feed=False) == []


def test_feed_is_not_stale_just_because_today_is_unfinished(clean):
    prices, closes = clean
    midday = pd.Timestamp("2026-12-01T17:00Z")  # Tuesday 12 PM ET, Monday's row is the latest
    assert quality.run_checks(prices, closes, now=midday) == []


def test_unadjusted_split(clean):
    prices, closes = clean
    broken = prices.copy()
    broken.loc["2026-10-01":, ["open", "high", "low", "close"]] /= 4  # 4:1 split, not adjusted
    assert "possible_split" in checks(run(broken, closes))


def test_spike_that_reverses(clean):
    prices, closes = clean
    broken = prices.copy()
    broken.iloc[90, :4] *= 1.35  # one bad print
    issues = run(broken, closes)
    assert "spike_reversal" in checks(issues)


def test_unexplained_outlier_is_an_error_until_logged(clean):
    prices, closes = clean
    jumped = prices.copy()
    jumped.loc["2026-11-23":, ["open", "high", "low", "close", "adj_close"]] *= 1.31
    closes_j = closes.copy()
    closes_j.loc["2026-11-23":, "NVDA"] *= 1.31
    issues = run(jumped, closes_j)
    assert "outlier_move" in checks(issues)
    events = pd.DataFrame({"date": ["2026-11-23"], "short": ["Huang reinstated"]})
    logged = run(jumped, closes_j, events)
    assert checks(logged) == []
    assert "outlier_move" in checks(logged, "warning")


def test_sector_wide_move_is_only_a_warning(clean):
    prices, closes = clean
    for frame, cols in [(prices, ["open", "high", "low", "close", "adj_close"]), (closes, ["NVDA", "SMH"])]:
        frame.loc["2026-11-20":, cols] *= 0.80
    issues = run(prices, closes)
    assert checks(issues) == []
    assert any(i.check == "outlier_move" and "sector moved" in i.detail for i in issues)


def test_peer_outlier_is_a_warning(clean):
    prices, closes = clean
    closes = closes.assign(AMD=closes["SMH"] * 1.5)
    closes.loc["2026-10-06":, "AMD"] *= 1.24
    issues = run(prices, closes)
    assert checks(issues) == []
    assert any(i.ticker.startswith("AMD") for i in issues)


def test_two_sources_disagree(clean):
    prices, closes = clean
    broken = closes.copy()
    broken.iloc[80, broken.columns.get_loc("NVDA")] *= 1.03
    broken.iloc[81:, broken.columns.get_loc("NVDA")] *= 1.03
    assert checks(run(prices, broken)) == ["source_mismatch"]


def test_report_files(clean, tmp_path):
    prices, closes = clean
    issues = run(prices.drop(pd.Timestamp("2026-11-24")), closes)
    report = quality.write_report(issues, tmp_path / "q.json", tmp_path / "q.md")
    assert report["status"] == "fail" and report["errors"] == 1
    assert json.loads((tmp_path / "q.json").read_text())["issues"][0]["check"] == "missing_sessions"
    assert "FAIL" in (tmp_path / "q.md").read_text()


def test_live_bar_during_market_hours(clean):
    prices, closes = clean
    during = pd.Timestamp("2026-12-01T18:00Z")  # Tuesday 1 PM ET, market open
    live = prices.iloc[[-1]].set_axis([pd.Timestamp("2026-12-01")])
    issues = quality.run_checks(pd.concat([prices, live]), closes, now=during)
    assert checks(issues) == ["unfinished_session"]
    after_close = pd.Timestamp("2026-12-01T22:00Z")
    assert quality.run_checks(pd.concat([prices, live]), closes, now=after_close) == []


def test_completed_only_drops_the_live_bar(clean):
    prices, _ = clean
    live = prices.iloc[[-1]].set_axis([pd.Timestamp("2026-12-01")])
    kept = quality.completed_only(pd.concat([prices, live]), now=pd.Timestamp("2026-12-01T18:00Z"))
    assert kept.index[-1] == pd.Timestamp("2026-11-30")


def test_outlier_check_needs_only_20_sessions_of_history(clean):
    prices, _closes = clean
    short = prices.iloc[-25:].copy()
    short.iloc[-2:, :5] *= 1.30  # a jump with 23 sessions before it
    issues = quality.check_series(short["close"], "NVDA", now=NOW, check_stale_feed=False)
    assert "outlier_move" in checks(issues)


def test_acknowledged_issue_becomes_a_warning():
    from quality import Issue, acknowledge

    issues = [
        Issue("stale_close", "error", "TSM (market_closes)", "2018-04-25", "stuck"),
        Issue("stale_close", "error", "TSM (market_closes)", "2018-05-01", "stuck"),
        Issue("stale_close", "error", "MU (market_closes)", "2018-04-25", "stuck"),
    ]
    out = acknowledge(issues, [{"ticker": "TSM", "check": "stale_close", "date": "2018-04-25", "note": "known"}])
    assert [i.severity for i in out] == ["warning", "error", "error"]
    assert out[0].detail.endswith("(acknowledged: known)")
