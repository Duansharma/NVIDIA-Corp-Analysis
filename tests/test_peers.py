"""Offline tests for compare.py, event_study.py and the peer step in run_month.py.

Uses synthetic closes built so the right answers are known in advance:
NVDA's daily return is exactly 2x SMH's, except on 2026-11-10 when NVDA jumps 10% while SMH is flat.
"""

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compare import beta, monthly_vs_peers, relative_performance, summary_stats
from event_study import event_study, load_event_list
from run_month import market_stats, run_month

EVENT_DAY = pd.Timestamp("2026-11-10")


@pytest.fixture
def market():
    idx = pd.bdate_range("2026-06-01", "2026-11-27", name="date")
    rng = np.random.default_rng(7)
    smh = rng.normal(0, 0.01, len(idx))
    smh[idx.get_loc(EVENT_DAY)] = 0.0
    nvda = 2 * smh
    nvda[idx.get_loc(EVENT_DAY)] = 0.10
    rets = pd.DataFrame(
        {
            "NVDA": nvda,
            "SMH": smh,
            "QQQ": smh * 0.5,
            "SPY": smh * 0.4,
            "AMD": rng.normal(0, 0.02, len(idx)),
            "AVGO": rng.normal(0, 0.015, len(idx)),
        },
        index=idx,
    )
    rets.iloc[0] = 0
    return (1 + rets).cumprod() * 100


@pytest.fixture
def events(tmp_path):
    path = tmp_path / "events.csv"
    pd.DataFrame(
        [
            {"date": "2026-11-10", "short": "Jump", "event": "Synthetic 10% jump", "source": "test"},
            {"date": "2026-11-08", "short": "Weekend", "event": "Sunday news, day 0 is Monday", "source": "test"},
            {"date": "2026-12-15", "short": "Future", "event": "After the data ends", "source": "test"},
            {
                "date": "2026-11-17",
                "short": "Earnings",
                "event": "Reported after the close",
                "source": "test",
                "after_close": True,
            },
        ]
    ).to_csv(path, index=False)
    return load_event_list(path, tmp_path / "missing_filings.csv")


def test_beta_is_two_outside_the_event(market):
    rets = market.pct_change().dropna().drop(EVENT_DAY)
    assert beta(rets["NVDA"], rets["SMH"]) == pytest.approx(2.0, abs=1e-6)


def test_relative_performance_columns(market):
    rel = relative_performance(market)
    for col in ["NVDA_ret_pct", "beta_60d_vs_SPY", "corr_60d_vs_SMH", "SMH_growth_of_100"]:
        assert col in rel
    assert rel["NVDA_growth_of_100"].iloc[0] == pytest.approx(100)
    assert rel["corr_60d_vs_SMH"].dropna().between(-1, 1).all()


def test_monthly_vs_peers(market):
    monthly = monthly_vs_peers(market)
    assert list(monthly.index)[-1] == "2026-11"
    row = monthly.loc["2026-11"]
    assert row["NVDA_minus_SMH_pct"] == pytest.approx(row["NVDA_pct"] - row["SMH_pct"], abs=0.02)
    assert "beta_vs_SPY" in summary_stats(market)


def test_event_study_abnormal_return(market, events):
    study = event_study(market, events)
    assert len(study) == 3  # the future event is dropped
    assert str(study[study["label"] == "Earnings"].iloc[0]["day0"]) == "2026-11-18"
    jump = study[study["label"] == "Jump"].iloc[0]
    assert jump["stock_0d_pct"] == pytest.approx(10.0, abs=0.01)
    assert jump["abn_vs_SMH_0d_pct"] == pytest.approx(10.0, abs=0.01)  # SMH flat that day
    weekend = study[study["label"] == "Weekend"].iloc[0]
    assert str(weekend["day0"]) == "2026-11-09"


def test_event_near_data_end_has_blank_long_window(market, events):
    late = events.copy()
    late.loc[0, "date"] = pd.Timestamp("2026-11-24")
    study = event_study(market, late.iloc[[0]])
    assert not np.isnan(study.loc[0, "stock_3d_pct"])
    assert np.isnan(study.loc[0, "stock_10d_pct"])


def test_run_month_writes_peer_outputs(market, events, tmp_path):
    prices = pd.DataFrame({"close": market["NVDA"], "volume": 1})
    row = run_month(
        pd.Period("2026-11"),
        "NVDA",
        prices,
        None,
        5.0,
        out_root=tmp_path,
        today=date(2026, 11, 28),
        market=market,
        event_list=events,
    )
    folder = tmp_path / "months" / "2026-11"
    assert (folder / "relative.csv").exists()
    study = pd.read_csv(folder / "event_study.csv")
    assert set(study["label"]) == {"Jump", "Weekend", "Earnings"}
    fields, returns = market_stats(pd.Period("2026-11"), market)
    assert row["stock_minus_sector_pct"] == pytest.approx(fields["stock_minus_sector_pct"])
    assert row["sector"] == "SMH" and "beta_vs_market" in row
    assert set(returns) == {"SMH", "QQQ", "SPY", "AMD", "AVGO"}
    saved = json.loads((folder / "summary.json").read_text())
    assert saved["returns"]["AMD"] == returns["AMD"]
    summary = pd.read_csv(tmp_path / "monthly_summary.csv")
    # the CSV view pivots the comparison returns back into columns
    for col in ["stock_minus_sector_pct", "SMH_return_pct", "AMD_return_pct", "beta_vs_market"]:
        assert col in summary.columns
