import hashlib
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import warehouse
from schema import TABLES


def digest(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def prices(days, close=100.0, ticker="NVDA"):
    return pd.DataFrame(
        {
            "ticker": ticker,
            "date": [date(2026, 11, d) for d in days],
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "adj_close": close,
            "volume": 1000,
        }
    )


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
        return pd.DataFrame(
            {
                "event_date": date(2026, 11, 20),
                "day0": date(2026, 11, 20),
                "label": labels,
                "kind": "news",
                "stock_0d_pct": 1.0,
            }
        )

    warehouse.replace("event_study", study(["A", "B"]), "NVDA", tmp_path)
    warehouse.replace("event_study", study(["X"]), "AMD", tmp_path)
    warehouse.replace("event_study", study(["A"]), "NVDA", tmp_path)  # B was removed from the event log
    df = warehouse.read("event_study", root=tmp_path)
    assert sorted(zip(df["ticker"], df["label"], strict=True)) == [("AMD", "X"), ("NVDA", "A")]


def test_unknown_columns_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="not in schema"):
        warehouse.upsert("prices", prices([2]).assign(mystery=1), tmp_path)


def test_missing_columns_become_null(tmp_path):
    warehouse.upsert(
        "monthly_summary", pd.DataFrame([{"ticker": "NVDA", "month": "2026-11", "month_return_pct": -26.46}]), tmp_path
    )
    row = warehouse.read("monthly_summary", root=tmp_path).iloc[0]
    assert row["month_return_pct"] == -26.46 and pd.isna(row["beta_vs_market"])


def test_closes_round_trip_and_sql(tmp_path):
    wide = pd.DataFrame(
        {"NVDA": [100.0, 110.0], "SMH": [50.0, 51.0]}, index=pd.DatetimeIndex(["2026-11-26", "2026-11-27"], name="date")
    )
    warehouse.upsert("market_closes", warehouse.closes_long(wide), tmp_path)
    pd.testing.assert_frame_equal(
        warehouse.closes_wide(tmp_path, ["NVDA", "SMH"]), wide, check_names=False, check_freq=False
    )
    with warehouse.connect(tmp_path) as con:
        ret = con.execute("""SELECT close / lag(close) OVER (ORDER BY date) - 1 FROM market_closes
                             WHERE ticker = 'NVDA' ORDER BY date""").fetchall()[-1][0]
    assert ret == pytest.approx(0.10)


def test_upgrade_converts_legacy_tables(tmp_path):
    """Tables written before config.yaml (NVDA specific columns) convert in place, once."""
    import duckdb

    legacy = {
        "filings": pd.DataFrame({"accession": ["a1"], "filing_date": [date(2026, 11, 17)], "form": ["8-K"]}),
        "event_study": pd.DataFrame(
            {
                "ticker": ["NVDA"],
                "event_date": [date(2026, 11, 23)],
                "day0": [date(2026, 11, 23)],
                "label": ["Huang reinstated"],
                "kind": ["news"],
                "nvda_0d_pct": [31.48],
                "abn_vs_SMH_0d_pct": [16.45],
            }
        ),
        "monthly_summary": pd.DataFrame(
            {
                "ticker": ["NVDA"],
                "month": ["2026-11"],
                "month_return_pct": [-25.45],
                "SMH_return_pct": [-14.02],
                "SPY_return_pct": [-3.02],
                "AMD_return_pct": [-15.26],
                "nvda_minus_SMH_pct": [-11.43],
                "nvda_minus_SPY_pct": [-22.43],
                "beta_vs_SPY": [3.28],
                "corr_vs_SPY": [0.7],
            }
        ),
    }
    with duckdb.connect() as con:
        for name, df in legacy.items():
            con.register("df", df)
            con.execute(f"COPY df TO '{warehouse.table_path(name, tmp_path)}' (FORMAT parquet)")
            con.unregister("df")
    done = warehouse.upgrade(tmp_path, "NVDA")
    assert len(done) == 3
    assert warehouse.upgrade(tmp_path, "NVDA") == []  # second run does nothing
    assert warehouse.read("filings", root=tmp_path)["ticker"].tolist() == ["NVDA"]
    assert warehouse.read("event_study", root=tmp_path)["stock_0d_pct"].tolist() == [31.48]
    s = warehouse.read("monthly_summary", root=tmp_path).iloc[0]
    assert (s["sector"], s["sector_return_pct"], s["stock_minus_sector_pct"], s["beta_vs_market"]) == (
        "SMH",
        -14.02,
        -11.43,
        3.28,
    )
    r = warehouse.read("monthly_returns", root=tmp_path).set_index("symbol")["return_pct"]
    assert r.to_dict() == {"AMD": -15.26, "SMH": -14.02, "SPY": -3.02}
    wide = warehouse.monthly_summary_wide("NVDA", tmp_path)
    assert wide.loc[0, "AMD_return_pct"] == -15.26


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
    noisy.iloc[0, 0] += 0.0002  # 0.00003%: Yahoo style revision, ignored
    warehouse.upsert("market_closes", warehouse.closes_long(noisy), tmp_path)
    assert digest(warehouse.table_path("market_closes", tmp_path)) == before
    corrected = wide.copy()
    corrected.iloc[1, 0] -= 0.40  # 0.07%: a dividend adjustment, stored
    warehouse.upsert("market_closes", warehouse.closes_long(corrected), tmp_path)
    assert warehouse.closes_wide(tmp_path)["SPY"].iloc[1] == pytest.approx(601.1)
    assert warehouse.closes_wide(tmp_path)["SPY"].iloc[0] == pytest.approx(600.1234)


def test_tables_written_before_a_new_column_still_read(tmp_path):
    import duckdb

    old = pd.DataFrame({"ticker": ["NVDA"], "month": ["2026-11"], "month_return_pct": [-25.45]})
    with duckdb.connect() as con:
        con.register("old", old)
        con.execute(f"COPY old TO '{warehouse.table_path('monthly_summary', tmp_path)}' (FORMAT parquet)")
    df = warehouse.read("monthly_summary", root=tmp_path)
    assert "vol_regime" in df.columns and df["vol_regime"].isna().all()
    assert not warehouse.monthly_summary_wide("NVDA", tmp_path).empty
