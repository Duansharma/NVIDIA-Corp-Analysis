import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import market_data  # noqa: E402


class FakeYF:
    """Stands in for yfinance: SMH fails like the 'database is locked' bug, the rest work."""

    def __init__(self, fail=("SMH",)):
        self.fail = set(fail)

    def download(self, ticker, **kwargs):
        if ticker in self.fail:
            return pd.DataFrame()
        idx = pd.bdate_range("2026-11-02", periods=5)
        cols = pd.MultiIndex.from_product([["Close"], [ticker]])
        return pd.DataFrame([[100.0], [101.0], [102.0], [103.0], [104.0]], index=idx, columns=cols)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(market_data.time, "sleep", lambda s: None)


def test_failed_ticker_is_dropped_not_all_rows(monkeypatch):
    monkeypatch.setitem(sys.modules, "yfinance", FakeYF())
    closes = market_data.fetch_closes("2026-11-01")
    assert len(closes) == 5
    assert "SMH" not in closes.columns and "NVDA" in closes.columns


def test_missing_nvda_stops(monkeypatch):
    monkeypatch.setitem(sys.modules, "yfinance", FakeYF(fail=("NVDA",)))
    with pytest.raises(SystemExit):
        market_data.fetch_closes("2026-11-01")
