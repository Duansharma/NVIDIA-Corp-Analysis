import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import sector as S


@pytest.fixture
def closes():
    """NVDA drops 10% on Nov 5 and PEER follows with half of it; LONER ignores NVDA entirely."""
    days = pd.bdate_range("2026-09-01", "2026-11-30")
    rng = np.random.default_rng(0)
    nv = rng.normal(0, 0.01, len(days))
    nv[days.get_loc(pd.Timestamp("2026-11-05"))] = -0.10
    noise = rng.normal(0, 0.002, len(days))
    rets = pd.DataFrame(
        {
            "NVDA": nv,
            "PEER": 0.5 * nv + noise,
            "LONER": rng.normal(0, 0.01, len(days)),
            "SMH": 0.3 * nv + noise,
            "SPY": noise,
        },
        index=days,
    )
    return 100 * (1 + rets).cumprod()


def test_month_returns_correlation_and_beta(closes):
    c = S.compare_month(closes, "2026-11", "NVDA", "SMH", ["NVDA", "PEER", "LONER"]).set_index("ticker")
    nov = closes.loc["2026-11"]
    base = closes.loc[:"2026-10-31"].iloc[-1]
    assert c.loc["PEER", "month_return_pct"] == pytest.approx((nov["PEER"].iloc[-1] / base["PEER"] - 1) * 100)
    assert c.loc["PEER", "vs_anchor_pct"] == pytest.approx(
        c.loc["PEER", "month_return_pct"] - c.loc["NVDA", "month_return_pct"]
    )
    assert c.loc["PEER", "corr_month"] > 0.9 and abs(c.loc["LONER", "corr_month"]) < 0.5
    assert c.loc["PEER", "beta_to_anchor"] == pytest.approx(0.5, abs=0.05)
    assert np.isnan(c.loc["NVDA", "corr_month"]) and c.loc["NVDA", "vs_anchor_pct"] == 0
    assert (c["max_drawdown_pct"] <= 0).all()


def test_event_day_moves_and_after_close_timing(closes):
    events = pd.DataFrame(
        {
            "date": ["2026-11-05", "2026-11-04", "2026-10-15"],
            "label": ["Same day news", "News after the close", "October news"],
            "after_close": [False, True, False],
        }
    )
    m = S.event_moves(closes, events, "2026-11", "SMH", "SPY", ["NVDA", "PEER"])
    assert set(m["day0"]) == {"2026-11-05"}  # the after close event also lands on Nov 5; October is left out
    nv = m[(m["ticker"] == "NVDA") & (m["event"] == "Same day news")].iloc[0]
    assert nv["move_pct"] == pytest.approx(-10.0)
    assert nv["abnormal_vs_sector_pct"] == pytest.approx(nv["move_pct"] - nv["sector_move_pct"])


def test_spillover_summary(closes):
    events = pd.DataFrame({"date": ["2026-11-05"], "label": ["Drop"], "after_close": [False]})
    m = S.event_moves(closes, events, "2026-11", "SMH", "SPY", ["NVDA", "PEER", "LONER"])
    s = S.spillover_summary(m, "NVDA").set_index("ticker")
    assert s.loc["PEER", "same_direction_pct"] == 100
    assert s.loc["PEER", "move_per_anchor_point"] == pytest.approx(0.5, abs=0.05)
