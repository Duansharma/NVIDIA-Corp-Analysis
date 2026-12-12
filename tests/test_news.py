import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import news  # noqa: E402
import unexplained as ux  # noqa: E402
from test_unexplained import LATEST, issue, moves_frame  # noqa: E402

FIX = Path(__file__).parent / "fixtures"
GDELT = (FIX / "gdelt_nvda_2026-12-04.json").read_text()
GOOGLE = (FIX / "google_nvda_2026-12-04.xml").read_text()


class FakeGet:
    """Stands in for HTTP: answers by URL, or raises to mimic a blocked source."""

    def __init__(self, gdelt=GDELT, google=GOOGLE):
        self.answers = {news.GDELT_URL: gdelt, news.GOOGLE_URL: google}
        self.calls = []

    def __call__(self, url, params, timeout=20):
        self.calls.append((url, params))
        a = self.answers[url]
        if isinstance(a, Exception):
            raise a
        return a


def searcher(tmp_path, get, **kw):
    return news.Searcher(tmp_path / "cache", get=get, today=date(2026, 12, 12), sleep=lambda s: None, **kw)


def test_parse_gdelt_keeps_english_and_converts_times():
    arts = news.parse_gdelt(GDELT)
    assert len(arts) == 5                                   # the German article is dropped
    assert arts[0].published == "2026-12-04T15:30:00+00:00" and arts[0].source == "reuters.com"


def test_gdelt_text_error_raises():
    try:
        news.parse_gdelt("Please limit requests to one every 5 seconds")
    except ValueError as e:
        assert "JSON" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_parse_google_strips_source_from_title():
    arts = news.parse_google(GOOGLE)
    assert arts[0].title == "Nvidia stock drops on export curbs report" and arts[0].source == "Bloomberg"


def test_rank_prefers_company_stock_direction_cause_and_major_source():
    top = news.rank(news.parse_gdelt(GDELT), "NVDA", "NVIDIA", -7.8, "2026-12-04")
    titles = [s.title for s in top]
    assert titles[0] == "Nvidia shares fall as Justice Department widens probe"
    assert top[0].label == "Probe" and top[0].event_date == "2026-12-04" and not top[0].after_close
    assert "Nvidia shares slide as Justice Department widens probe" not in titles   # near duplicate
    assert all("Apple" not in t for t in titles)                                    # not the company
    assert titles.index("Nvidia stock jumps after upgrade") > 0                     # wrong direction


def test_evening_news_the_day_before_is_logged_after_close():
    top = news.rank(news.parse_gdelt(GDELT), "NVDA", "NVIDIA", -7.8, "2026-12-04")
    ceo = next(s for s in top if s.title.startswith("Nvidia CEO"))
    assert ceo.event_date == "2026-12-03" and ceo.after_close is True   # 18:00 ET on Dec 3


def test_events_row_is_valid_csv():
    top = news.rank(news.parse_gdelt(GDELT), "NVDA", "NVIDIA", -7.8, "2026-12-04")
    row = news.events_row(top[0], -7.8)
    assert row == ("2026-12-04,Probe,Nvidia shares fall as Justice Department widens probe (reuters.com),"
                   "https://www.reuters.com/technology/nvidia-shares-fall-probe-2026-12-04/,False")


def test_search_is_cached_and_not_refetched(tmp_path):
    get = FakeGet()
    s = searcher(tmp_path, get)
    first = news.suggest(s, "NVDA", "NVIDIA", "2026-12-04", -7.8)
    again = news.suggest(searcher(tmp_path, get), "NVDA", "NVIDIA", "2026-12-04", -7.8)
    assert first == again and len(get.calls) == 1
    cached = json.loads((tmp_path / "cache" / "2026-12-04.json").read_text())
    assert cached["provider"] == "gdelt" and len(cached["articles"]) == 5


def test_recent_moves_are_not_cached(tmp_path):
    get = FakeGet()
    news.suggest(searcher(tmp_path, get), "NVDA", "NVIDIA", "2026-12-11", -6.0)
    assert not (tmp_path / "cache" / "2026-12-11.json").exists()


def test_falls_back_to_google_when_gdelt_fails(tmp_path):
    get = FakeGet(gdelt=ConnectionError("blocked"))
    s = searcher(tmp_path, get)
    top = news.suggest(s, "NVDA", "NVIDIA", "2026-12-04", -7.8)
    assert [x.title for x in top] == ["Nvidia stock drops on export curbs report"]   # Dec 1 item is outside the window
    assert top[0].label == "Export curbs" and s.failures[0].startswith("gdelt 2026-12-04: ConnectionError")


def test_every_source_failing_returns_none_and_caches_nothing(tmp_path):
    get = FakeGet(gdelt=ConnectionError("blocked"), google=TimeoutError("slow"))
    assert news.suggest(searcher(tmp_path, get), "NVDA", "NVIDIA", "2026-12-04", -7.8) is None
    assert not (tmp_path / "cache").exists()


def test_call_cap_stops_searching(tmp_path):
    get = FakeGet()
    s = searcher(tmp_path, get, max_calls=1)
    assert news.suggest(s, "NVDA", "NVIDIA", "2026-11-05", -9.0) is not None
    assert news.suggest(s, "NVDA", "NVIDIA", "2026-10-15", 5.5) is None


def test_gdelt_query_uses_name_ticker_and_utc_window():
    get = FakeGet()
    news.fetch_gdelt("NVDA", "NVIDIA", "2026-12-04", get=get)
    params = get.calls[0][1]
    assert params["query"] == "(NVIDIA OR NVDA) sourcelang:english"
    assert params["startdatetime"] == "20261203050000" and params["enddatetime"] == "20261205050000"


# the suggestions in the issues

def fake_suggest(found):
    return lambda move: found


SUG = news.rank(news.parse_gdelt(GDELT), "NVDA", "NVIDIA", -7.8, "2026-12-04")


def test_new_issue_lists_headlines_and_a_ready_row():
    plan = ux.plan_issues("NVDA", moves_frame(), [], "data/events.csv", LATEST, suggest=fake_suggest(SUG))
    body = plan.create[0][1]
    assert "### Possible causes from the news" in body
    assert "[Nvidia shares fall as Justice Department widens probe](https://www.reuters.com/" in body
    assert news.events_row(SUG[0], 6.0) in body
    backlog = plan.create[1][1]
    assert "Top headline" in backlog and "(reuters.com)" in backlog


def test_existing_open_issue_gets_suggestions_once():
    first = ux.plan_issues("NVDA", moves_frame(), [], "data/events.csv", LATEST)    # opened before this step
    existing = [issue(i + 1, b, title=t) for i, (t, b) in enumerate(first.create)]
    plan = ux.plan_issues("NVDA", moves_frame(), existing, "data/events.csv", LATEST, suggest=fake_suggest(SUG))
    assert {n for n, _, _ in plan.update} == {1, 2} and not plan.create
    updated = [issue(n, b, title=t) for n, t, b in plan.update]
    again = ux.plan_issues("NVDA", moves_frame(), updated, "data/events.csv", LATEST, suggest=fake_suggest(SUG))
    assert not again.update and not again.create


def test_failed_search_leaves_existing_issue_alone():
    first = ux.plan_issues("NVDA", moves_frame(), [], "data/events.csv", LATEST)
    existing = [issue(1, first.create[0][1], title=first.create[0][0])]
    plan = ux.plan_issues("NVDA", moves_frame(), existing, "data/events.csv", LATEST, suggest=fake_suggest(None))
    assert all(n != 1 for n, _, _ in plan.update)


def test_no_headlines_says_so():
    plan = ux.plan_issues("NVDA", moves_frame(), [], "data/events.csv", LATEST, suggest=fake_suggest([]))
    assert "No headlines naming the company were found" in plan.create[0][1]
    assert "none found" in plan.create[1][1]


def test_older_move_with_open_issue_stays_out_of_backlog():
    moves = moves_frame()
    existing = [issue(7, "<!-- unexplained-move:NVDA:2026-11-05 -->", title="old")]
    plan = ux.plan_issues("NVDA", moves, existing, "data/events.csv", LATEST)
    backlog = next(b for t, b in plan.create if t.startswith("Backlog"))
    assert "2026-11-05" not in backlog and "Backlog: 1 unexplained" in next(t for t, _ in plan.create if t.startswith("Backlog"))


def test_a_source_that_keeps_failing_is_skipped_for_the_run(tmp_path):
    get = FakeGet(gdelt=ConnectionError("blocked"), google=ConnectionError("blocked"))
    s = searcher(tmp_path, get)
    for d in ["2026-10-01", "2026-10-02", "2026-10-03", "2026-10-06", "2026-10-07"]:
        assert news.suggest(s, "NVDA", "NVIDIA", d, -6.0) is None
    assert len(get.calls) == 6


def test_gdelt_punctuation_spacing_is_cleaned():
    assert news.clean_title("At Least 50 % Below , says CEO ( again )") == "At Least 50% Below, says CEO (again)"
