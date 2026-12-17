import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fetch_filings
from event_study import event_study, load_event_list

FIXTURE = Path(__file__).parent / "fixtures" / "edgar_submissions.json"
CIK = "0001045810"


@pytest.fixture
def submissions():
    return json.loads(FIXTURE.read_text())


def test_parse_keeps_only_8k_since_date(submissions):
    df = fetch_filings.parse_filings(submissions, CIK, ["8-K"], "2026-01-01")
    assert list(df["filing_date"]) == ["2026-11-12", "2026-11-17", "2026-11-23"]


def test_after_close_from_acceptance_time(submissions):
    df = fetch_filings.parse_filings(submissions, CIK, ["8-K"], "2026-01-01").set_index("filing_date")
    assert bool(df.loc["2026-11-17", "after_close"]) is True  # earnings at 4:21 PM
    assert bool(df.loc["2026-11-12", "after_close"]) is False  # 8:52 AM, before the open
    assert df.loc["2026-11-17", "accepted_time_et"] == "16:21:33"  # 21:21 UTC in winter
    assert df.loc["2026-11-12", "accepted_time_et"] == "08:52:41"


def test_daylight_saving_and_market_hours():
    def one(ts):
        data = {
            "filings": {
                "recent": {
                    "accessionNumber": ["0001045810-26-000001"],
                    "filingDate": [ts[:10]],
                    "form": ["8-K"],
                    "primaryDocument": ["x.htm"],
                    "primaryDocDescription": ["8-K"],
                    "items": ["8.01"],
                    "acceptanceDateTime": [ts],
                }
            }
        }
        return fetch_filings.parse_filings(data, CIK, ["8-K"], "2000-01-01").iloc[0]

    summer = one("2026-05-20T20:21:19.000Z")  # EDT, UTC minus 4
    assert summer["accepted_time_et"] == "16:21:19" and bool(summer["after_close"])
    midday = one("2026-07-02T18:30:00.000Z")  # 2:30 PM ET, market still open
    assert midday["accepted_time_et"] == "14:30:00" and not bool(midday["after_close"])


def test_item_names_skip_exhibits(submissions):
    df = fetch_filings.parse_filings(submissions, CIK, ["8-K"], "2026-01-01").set_index("filing_date")
    assert df.loc["2026-11-17", "item_names"] == "Earnings results"
    assert df.loc["2026-11-12", "item_names"] == "Executive or director change"
    assert (
        fetch_filings.describe_items("1.01,2.03,7.01")
        == "Material agreement; New debt or obligation; Reg FD disclosure"
    )
    assert fetch_filings.describe_items("6.99") == "Item 6.99"


def test_missing_items_and_acceptance_fields(submissions):
    recent = submissions["filings"]["recent"]
    del recent["items"], recent["acceptanceDateTime"]
    df = fetch_filings.parse_filings(submissions, CIK, ["8-K"], "2026-01-01")
    assert len(df) == 3
    assert (df["item_names"] == "").all()
    assert not df["after_close"].any()


def test_url_built_from_accession(submissions):
    df = fetch_filings.parse_filings(submissions, CIK, ["8-K"], "2026-11-12")
    assert df.iloc[0]["url"] == (
        "https://www.sec.gov/Archives/edgar/data/1045810/000104581026000082/nvidiaannouncesceotransiti.htm"
    )


def test_retries_on_rate_limit(monkeypatch, submissions):
    calls = []

    class Resp:
        def __init__(self, code):
            self.status_code = code

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(self.status_code)

        def json(self):
            return submissions

    def fake_get(url, headers, timeout):
        calls.append(headers["User-Agent"])
        return Resp(429 if len(calls) == 1 else 200)

    monkeypatch.setattr(fetch_filings.requests, "get", fake_get)
    monkeypatch.setattr(fetch_filings.time, "sleep", lambda s: None)
    assert fetch_filings.get_submissions(CIK, "Test test@example.com")["name"] == "NVIDIA CORP"
    assert len(calls) == 2


def test_filings_flow_into_event_study(submissions, tmp_path):
    fetch_filings.parse_filings(submissions, CIK, ["8-K"], "2026-01-01").to_csv(tmp_path / "filings.csv", index=False)
    pd.DataFrame(
        [{"date": "2026-11-17", "short": "Q3 results", "event": "Earnings", "source": "", "after_close": True}]
    ).to_csv(tmp_path / "events.csv", index=False)
    idx = pd.bdate_range("2026-10-01", "2026-12-15", name="date")
    closes = pd.DataFrame({t: np.linspace(100, 120, len(idx)) for t in ["NVDA", "SMH", "QQQ"]}, index=idx)

    study = event_study(closes, load_event_list(tmp_path / "events.csv", tmp_path / "filings.csv"))
    earn = study[study["label"] == "8-K: Earnings results"].iloc[0]
    assert str(earn["day0"]) == "2026-11-18"  # filed after the close
    assert bool(earn["same_day_as_news"]) is True  # same reaction day as the news row
    ceo = study[study["label"] == "8-K: Executive or director change"]
    assert set(ceo["day0"].astype(str)) == {"2026-11-12", "2026-11-23"}
    assert not ceo["same_day_as_news"].any()


def test_check_cik_stops_on_a_mismatched_ticker():
    import pytest

    from fetch_filings import check_cik

    check_cik({"name": "NVIDIA CORP", "tickers": ["NVDA"]}, "0001045810", "NVDA")
    check_cik({"name": "OLD FILER"}, "0000000001", "XYZ")  # no tickers listed: nothing to check
    with pytest.raises(SystemExit, match="not AMD"):
        check_cik({"name": "NVIDIA CORP", "tickers": ["NVDA"]}, "0001045810", "AMD")
