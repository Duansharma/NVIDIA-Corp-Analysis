import hashlib
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import warehouse  # noqa: E402
from schema import TABLES  # noqa: E402


def digest(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def prices(days, close=100.0, ticker="NVDA"):
    return pd.DataFrame({"ticker": ticker, "date": [date(2026, 11, d) for d in days], "open": close,
                         "high": close, "low": close, "close": close, "adj_close": close, "volume": 1000})


def test_upsert_adds_and_replaces(tmp_path):
    assert warehouse.upsert("prices", prices([2, 3, 4]), tmp_path) == 3
    # a corrected close for Nov 4 plus a new day
    assert warehouse.upsert("prices", prices([4, 5], close=200.0), tmp_path) == 4
    df = warehouse.read("prices", root=tmp_path).set_index("date")
    assert df.loc[pd.Timestamp("2026-11-03"), "close"] == 100.0
    assert df.loc[pd.Timestamp("2026-11-04"), "close"] == 200.0


def test_upsert_is_idempotent_to_the_byte(tmp_path):
    warehouse.upsert("prices", prices([2, 3, 4]), tmp_path)
    before = digest(warehouse.table_path("prices", tmp_path))
    warehouse.upsert("prices", prices([4, 3, 2]), tmp_path)  # same rows, different order
    assert digest(warehouse.table_path("prices", tmp_path)) == before


def test_tickers_are_kept_apart(tmp_path):
    warehouse.upsert("prices", prices([2, 3]), tmp_path)
    warehouse.upsert("prices", prices([2, 3], close=50.0, ticker="AMD"), tmp_path)
    assert len(warehouse.read("prices", root=tmp_path)) == 4
    assert warehouse.prices_wide("AMD", tmp_path)["close"].tolist() == [50.0, 50.0]


def test_replace_drops_stale_rows_for_that_ticker_only(tmp_path):
    def study(labels):
        return pd.DataFrame({"event_date": date(2026, 11, 20), "day0": date(2026, 11, 20),
                             "label": labels, "kind": "news", "nvda_0d_pct": 1.0})
    warehouse.replace("event_study", study(["A", "B"]), "NVDA", tmp_path)
    warehouse.replace("event_study", study(["X"]), "AMD", tmp_path)
    warehouse.replace("event_study", study(["A"]), "NVDA", tmp_path)  # B was removed from the event log
    df = warehouse.read("event_study", root=tmp_path)
    assert sorted(zip(df["ticker"], df["label"])) == [("AMD", "X"), ("NVDA", "A")]


def test_unknown_columns_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="not in schema"):
        warehouse.upsert("prices", prices([2]).assign(mystery=1), tmp_path)


def test_missing_columns_become_null(tmp_path):
    warehouse.upsert("monthly_summary", pd.DataFrame([{"ticker": "NVDA", "month": "2026-11",
                                                       "month_return_pct": -26.46}]), tmp_path)
    row = warehouse.read("monthly_summary", root=tmp_path).iloc[0]
    assert row["month_return_pct"] == -26.46 and pd.isna(row["beta_vs_SPY"])


def test_closes_round_trip_and_sql(tmp_path):
    wide = pd.DataFrame({"NVDA": [100.0, 110.0], "SMH": [50.0, 51.0]},
                        index=pd.DatetimeIndex(["2026-11-26", "2026-11-27"], name="date"))
    warehouse.upsert("market_closes", warehouse.closes_long(wide), tmp_path)
    pd.testing.assert_frame_equal(warehouse.closes_wide(tmp_path, ["NVDA", "SMH"]), wide,
                                  check_names=False, check_freq=False)
    with warehouse.connect(tmp_path) as con:
        ret = con.execute("""SELECT close / lag(close) OVER (ORDER BY date) - 1 FROM market_closes
                             WHERE ticker = 'NVDA' ORDER BY date""").fetchall()[-1][0]
    assert ret == pytest.approx(0.10)


def test_migrate_then_export_reproduces_csvs(tmp_path):
    """The real repo CSVs survive a trip through the warehouse unchanged."""
    repo_data = Path(__file__).resolve().parents[1] / "data"
    if not (repo_data / "monthly_summary.csv").exists():
        pytest.skip("no stored data yet")
    data = tmp_path / "data"
    data.mkdir()
    for name in ["prices", "market_closes", "events", "filings", "event_study", "monthly_summary"]:
        if (repo_data / f"{name}.csv").exists():
            (data / f"{name}.csv").write_bytes((repo_data / f"{name}.csv").read_bytes())
    root = tmp_path / "warehouse"
    warehouse.migrate(data, root)
    originals = {f: pd.read_csv(data / f) for f in ["prices.csv", "filings.csv", "monthly_summary.csv"]}
    warehouse.export_csvs(root, data)
    for f, original in originals.items():
        pd.testing.assert_frame_equal(pd.read_csv(data / f), original, check_dtype=False)


def test_every_table_has_a_key_in_its_columns():
    for t in TABLES.values():
        assert set(t.key) <= set(t.columns), t.name
        assert t.mode in ("upsert", "replace")


def test_rounded_price_noise_changes_nothing(tmp_path):
    """Yahoo's tiny daily revisions to adjusted closes must not rewrite the table once rounded."""
    wide = pd.DataFrame({"NVDA": [149.04040527]}, index=pd.DatetimeIndex(["2025-01-06"], name="date"))
    warehouse.upsert("market_closes", warehouse.closes_long(wide.round(4)), tmp_path)
    before = digest(warehouse.table_path("market_closes", tmp_path))
    jitter = wide + 0.00003
    warehouse.upsert("market_closes", warehouse.closes_long(jitter.round(4)), tmp_path)
    assert digest(warehouse.table_path("market_closes", tmp_path)) == before


def test_tolerance_ignores_provider_noise_but_keeps_real_corrections(tmp_path):
    wide = pd.DataFrame({"SPY": [600.1234, 601.5]}, index=pd.DatetimeIndex(["2025-01-06", "2025-01-07"], name="date"))
    warehouse.upsert("market_closes", warehouse.closes_long(wide), tmp_path)
    before = digest(warehouse.table_path("market_closes", tmp_path))
    noisy = wide.copy()
    noisy.iloc[0, 0] += 0.0002          # 0.00003%: Yahoo style revision, ignored
    warehouse.upsert("market_closes", warehouse.closes_long(noisy), tmp_path)
    assert digest(warehouse.table_path("market_closes", tmp_path)) == before
    corrected = wide.copy()
    corrected.iloc[1, 0] -= 0.40        # 0.07%: a dividend adjustment, stored
    warehouse.upsert("market_closes", warehouse.closes_long(corrected), tmp_path)
    assert warehouse.closes_wide(tmp_path)["SPY"].iloc[1] == pytest.approx(601.1)
    assert warehouse.closes_wide(tmp_path)["SPY"].iloc[0] == pytest.approx(600.1234)
