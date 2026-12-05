import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import quality  # noqa: E402
import unexplained as ux  # noqa: E402

DAYS = quality.sessions("2026-10-01", "2026-12-04")
LATEST = "2026-12-04"


def closes_with(jumps: dict[str, float], sector_jumps: dict[str, float] | None = None) -> pd.DataFrame:
    """Flat prices on real NYSE days, with a jump (in %) on the given days."""
    stock = pd.Series(1.0, index=DAYS)
    sector = pd.Series(1.0, index=DAYS)
    for d, pct in jumps.items():
        stock[stock.index >= pd.Timestamp(d)] *= 1 + pct / 100
    for d, pct in (sector_jumps or {}).items():
        sector[sector.index >= pd.Timestamp(d)] *= 1 + pct / 100
    return pd.DataFrame({"NVDA": stock * 150, "SMH": sector * 300})


def events(*rows):
    return pd.DataFrame([{"date": d, "short": s, "after_close": a} for d, s, a in rows],
                        columns=["date", "short", "after_close"])


NO_FILINGS = pd.DataFrame(columns=["filing_date", "item_names", "after_close", "form"])


def test_small_moves_are_ignored():
    moves = ux.find_unexplained(closes_with({"2026-11-10": 4.9}), events(), NO_FILINGS, "SMH")
    assert moves.empty


def test_unexplained_move_and_abnormal_vs_sector():
    moves = ux.find_unexplained(closes_with({"2026-11-20": -14.0}, {"2026-11-20": -10.0}),
                                events(), NO_FILINGS, "SMH")
    m = moves.iloc[0]
    assert (m["date"], m["move_pct"], m["sector_move_pct"], m["abnormal_vs_sector_pct"], m["explained"]) == \
        ("2026-11-20", -14.0, -10.0, -4.0, False)


def test_event_within_one_session_explains():
    c = closes_with({"2026-11-20": -14.0, "2026-11-12": -6.0, "2026-11-04": 7.0})
    moves = ux.find_unexplained(c, events(("2026-11-19", "Day before", False),      # one session early
                                          ("2026-11-09", "Too early", False)),      # three sessions early
                                NO_FILINGS, "SMH").set_index("date")
    assert moves.loc["2026-11-20", "explained_by"] == "Day before"
    assert not moves.loc["2026-11-12", "explained"]
    assert not moves.loc["2026-11-04", "explained"]


def test_after_close_event_explains_the_next_day_and_weekends_roll_forward():
    c = closes_with({"2026-11-18": -3.0, "2026-11-23": 31.5, "2026-11-24": -5.9})
    moves = ux.find_unexplained(c, events(("2026-11-17", "Earnings", True),
                                          ("2026-11-22", "Sunday news", False)),
                                NO_FILINGS, "SMH").set_index("date")
    assert moves.loc["2026-11-23", "explained_by"] == "Sunday news"     # day 0 is Monday
    assert moves.loc["2026-11-24", "explained_by"] == "Sunday news"     # within one session


def test_filings_explain_too():
    c = closes_with({"2026-11-13": -8.0})
    filings = pd.DataFrame([{"filing_date": "2026-11-12", "item_names": "Executive or director change",
                             "after_close": True, "form": "8-K"}])
    m = ux.find_unexplained(c, events(), filings, "SMH").iloc[0]
    assert m["explained_by"] == "Executive or director change"


def moves_frame():
    c = closes_with({"2026-12-03": 6.0, "2026-11-05": -9.0, "2026-10-15": 5.5, "2026-11-23": 31.5})
    return ux.find_unexplained(c, events(("2026-11-23", "Huang reinstated", False)), NO_FILINGS, "SMH")


def issue(number, body, state="open", title="t"):
    return {"number": number, "state": state, "title": title, "body": body}


def test_plan_recent_gets_its_own_issue_and_older_go_to_one_backlog():
    plan = ux.plan_issues("NVDA", moves_frame(), [], "data/events.csv", LATEST)
    titles = [t for t, _ in plan.create]
    assert titles == ["Unexplained +6.0% move in NVDA on 2026-12-03", "Backlog: 2 unexplained big moves in NVDA"]
    move_body = plan.create[0][1]
    assert "<!-- unexplained-move:NVDA:2026-12-03 -->" in move_body
    assert "2026-12-03,SHORT LABEL," in move_body and "Abnormal vs SMH" in move_body
    backlog_body = plan.create[1][1]
    assert "2026-11-05" in backlog_body and "2026-10-15" in backlog_body
    assert "2026-11-23" not in backlog_body          # already in the event log
    assert not plan.update and not plan.close


def test_rerun_opens_nothing_new():
    first = ux.plan_issues("NVDA", moves_frame(), [], "data/events.csv", LATEST)
    existing = [issue(i + 1, body, title=title) for i, (title, body) in enumerate(first.create)]
    again = ux.plan_issues("NVDA", moves_frame(), existing, "data/events.csv", LATEST)
    assert not again.create and not again.update and not again.close


def test_issue_closed_by_hand_is_not_reopened():
    existing = [issue(7, "<!-- unexplained-move:NVDA:2026-12-03 -->", state="closed")]
    plan = ux.plan_issues("NVDA", moves_frame(), existing, "data/events.csv", LATEST)
    assert not any("2026-12-03" in t for t, _ in plan.create)


def test_logging_the_event_closes_the_issue_and_shrinks_the_backlog():
    first = ux.plan_issues("NVDA", moves_frame(), [], "data/events.csv", LATEST)
    existing = [issue(i + 1, body, title=title) for i, (title, body) in enumerate(first.create)]
    c = closes_with({"2026-12-03": 6.0, "2026-11-05": -9.0, "2026-10-15": 5.5, "2026-11-23": 31.5})
    logged = ux.find_unexplained(c, events(("2026-11-23", "Huang reinstated", False),
                                           ("2026-12-03", "New product", False),
                                           ("2026-11-05", "China report", False)), NO_FILINGS, "SMH")
    plan = ux.plan_issues("NVDA", logged, existing, "data/events.csv", LATEST)
    assert plan.close == [(1, "Explained by: New product. Closing.")]
    assert plan.update[0][0] == 2 and plan.update[0][1] == "Backlog: 1 unexplained big moves in NVDA"


def test_backlog_closes_when_everything_is_explained():
    existing = [issue(3, "<!-- unexplained-backlog:NVDA -->")]
    c = closes_with({"2026-11-23": 31.5})
    moves = ux.find_unexplained(c, events(("2026-11-23", "Huang reinstated", False)), NO_FILINGS, "SMH")
    plan = ux.plan_issues("NVDA", moves, existing, "data/events.csv", LATEST)
    assert plan.close[0][0] == 3


def test_tickers_do_not_see_each_others_issues():
    existing = [issue(9, "<!-- unexplained-move:AMD:2026-12-03 -->")]
    plan = ux.plan_issues("NVDA", moves_frame(), existing, "data/events.csv", LATEST)
    assert any("2026-12-03" in t for t, _ in plan.create)


def test_apply_calls_github():
    calls = []

    class FakeGitHub:
        def create(self, title, body):
            calls.append(("create", title))
            return 42

        def update(self, number, title, body):
            calls.append(("update", number))

        def close(self, number, comment):
            calls.append(("close", number))

    plan = ux.Plan(create=[("A", "a")], update=[(2, "B", "b")], close=[(3, "done")])
    ux.apply(plan, FakeGitHub())
    assert calls == [("create", "A"), ("update", 2), ("close", 3)]
