import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from run_month import month_range, parse_month, run_month, upsert_summary

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample_nov2026.csv"
TODAY = date(2026, 11, 27)


@pytest.fixture
def prices():
    return pd.read_csv(SAMPLE, index_col="date", parse_dates=True)


def test_parse_month_keywords():
    assert str(parse_month("current", TODAY)) == "2026-11"
    assert str(parse_month("previous", TODAY)) == "2026-10"
    assert str(parse_month("2025-01", TODAY)) == "2025-01"
    assert [str(m) for m in month_range(pd.Period("2026-10"), pd.Period("2027-01"))] == [
        "2026-10",
        "2026-11",
        "2026-12",
        "2027-01",
    ]


def test_run_month_writes_folder_and_summary(prices, tmp_path):
    row = run_month(pd.Period("2026-11"), "NVDA", prices, None, 5.0, out_root=tmp_path, today=TODAY)
    folder = tmp_path / "months" / "2026-11"
    for name in ["prices.csv", "analysis.csv", "big_moves.csv", "chart.png", "summary.json"]:
        assert (folder / name).exists(), name

    assert row["complete"] is False  # month to date on Nov 27
    assert row["end_price"] == 150.49
    assert row["low_close"] == 125.53
    assert row["best_day"] == "2026-11-23" and row["best_day_pct"] == pytest.approx(31.48, abs=0.01)
    assert row["worst_day"] == "2026-11-20" and row["worst_day_pct"] == pytest.approx(-14.01, abs=0.01)
    assert row["big_move_days"] == 5
    assert json.loads((folder / "summary.json").read_text())["month"] == "2026-11"


def test_month_with_no_data_is_skipped(prices, tmp_path):
    assert run_month(pd.Period("2026-08"), "NVDA", prices, None, 5.0, out_root=tmp_path, today=TODAY) is None


def test_upsert_replaces_same_month(tmp_path):
    path = tmp_path / "summary.csv"
    upsert_summary({"ticker": "NVDA", "month": "2026-11", "end_price": 1.0}, path)
    upsert_summary({"ticker": "NVDA", "month": "2026-10", "end_price": 2.0}, path)
    table = upsert_summary({"ticker": "NVDA", "month": "2026-11", "end_price": 3.0}, path)
    assert list(table["month"]) == ["2026-10", "2026-11"]
    assert table.loc[table["month"] == "2026-11", "end_price"].item() == 3.0


def test_incomplete_last_bar_is_ignored(prices, tmp_path):
    bad = prices.copy()
    bad.loc[pd.Timestamp("2026-11-30"), "close"] = float("nan")
    row = run_month(pd.Period("2026-11"), "NVDA", bad, None, 5.0, out_root=tmp_path, today=TODAY)
    assert row["end_price"] == 150.49
