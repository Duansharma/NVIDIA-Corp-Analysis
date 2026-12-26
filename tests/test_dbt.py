"""Build the dbt project against the committed warehouse: every model, schema test and comparison
with the Python output has to pass. Only finished months are compared here, because committed data
can be mid refresh between runs; the daily workflow's own dbt step also checks the current month.
Skipped when dbt isn't installed."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DBT = shutil.which("dbt")


def _build(tmp_path, warehouse):
    env = {
        **os.environ,
        "WAREHOUSE_DIR": str(warehouse),
        "DBT_DUCKDB_PATH": str(tmp_path / "dbt.duckdb"),
        "DBT_SEND_ANONYMOUS_USAGE_STATS": "false",
    }
    r = subprocess.run(
        [
            DBT,
            "build",
            "--project-dir",
            str(ROOT / "dbt"),
            "--profiles-dir",
            str(ROOT / "dbt"),
            "--target-path",
            str(tmp_path / "target"),
            "--log-path",
            str(tmp_path / "logs"),
            "--vars",
            "{compare_current_month: false}",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    return r


@pytest.mark.skipif(DBT is None, reason="dbt-duckdb is not installed")
def test_dbt_build_passes(tmp_path):
    r = _build(tmp_path, ROOT / "data" / "warehouse")
    assert r.returncode == 0, r.stdout[-3000:]
    assert "ERROR=0" in r.stdout


@pytest.mark.skipif(DBT is None, reason="dbt-duckdb is not installed")
def test_dividend_readjustment_of_a_monthly_ticker_passes(tmp_path):
    """The daily run refreshes AVGO's closes as NVDA's peer, but AVGO's own drawdowns only monthly.
    After an ex-dividend day Yahoo scales every old adjusted close by the same factor, which broke
    the daily build from 2026-12-22. Depths and dates still match, so the build must pass."""
    import duckdb

    warehouse = tmp_path / "warehouse"
    shutil.copytree(ROOT / "data" / "warehouse", warehouse)
    f = (warehouse / "market_closes.parquet").as_posix()
    duckdb.execute(
        f"copy (select * replace (case when ticker = 'AVGO' then close * 0.9985 else close end as close) "
        f"from read_parquet('{f}')) to '{f}.new' (format parquet)"
    )
    os.replace(f + ".new", f)
    r = _build(tmp_path, warehouse)
    assert r.returncode == 0, r.stdout[-3000:]
