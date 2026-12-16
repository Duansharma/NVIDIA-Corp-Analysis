import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analyze import add_metrics, big_moves

# NVDA closes from November 2026 news reports (Nov 24 and 25 derived from reported % moves)
CLOSES = {
    "2026-11-19": 145.98,
    "2026-11-20": 125.53,
    "2026-11-23": 165.05,
    "2026-11-24": 155.38,
    "2026-11-25": 149.30,
    "2026-11-27": 150.49,
}


@pytest.fixture
def prices():
    idx = pd.to_datetime(list(CLOSES))
    return pd.DataFrame({"close": list(CLOSES.values()), "volume": 0}, index=idx)


def test_daily_pct(prices):
    df = add_metrics(prices)
    assert df.loc["2026-11-20", "daily_pct"] == pytest.approx(-14.01, abs=0.01)
    assert df.loc["2026-11-23", "daily_pct"] == pytest.approx(31.48, abs=0.01)


def test_drawdown_never_positive(prices):
    df = add_metrics(prices)
    assert (df["drawdown_pct"] <= 0).all()
    assert df.loc["2026-11-23", "drawdown_pct"] == pytest.approx(0)


def test_big_moves_threshold(prices):
    df = add_metrics(prices)
    moves = big_moves(df, None, threshold=5)
    assert list(moves.index.strftime("%Y-%m-%d")) == ["2026-11-20", "2026-11-23", "2026-11-24"]
