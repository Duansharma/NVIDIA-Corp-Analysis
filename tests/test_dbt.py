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


@pytest.mark.skipif(DBT is None, reason="dbt-duckdb is not installed")
def test_dbt_build_passes(tmp_path):
    env = {
        **os.environ,
        "WAREHOUSE_DIR": str(ROOT / "data" / "warehouse"),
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
    assert r.returncode == 0, r.stdout[-3000:]
    assert "ERROR=0" in r.stdout
