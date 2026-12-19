"""Print the rows behind each failed dbt test, so a failing run says what didn't match.

Reads target/run_results.json, runs each failed test's compiled SQL against the dbt database again
and prints up to 20 rows. Used by the daily workflow when dbt build fails.
"""

import json
import os
from pathlib import Path

import duckdb

HERE = Path(__file__).resolve().parent


def main() -> None:
    target = HERE / "target"
    results = json.loads((target / "run_results.json").read_text())["results"]
    failed = [r for r in results if r["status"] in ("fail", "error") and r["unique_id"].startswith("test.")]
    if not failed:
        print("no failed tests")
        return
    con = duckdb.connect(os.environ.get("DBT_DUCKDB_PATH", str(target / "nvda.duckdb")), read_only=True)
    for r in failed:
        sql = r.get("compiled_code")
        print(f"\n### {r['unique_id']} ({r['status']})")
        if not sql:
            print(r.get("message", ""))
            continue
        try:
            print(con.sql(sql).limit(20).df().to_string(index=False))
        except Exception as e:
            print(f"could not rerun: {e}")


if __name__ == "__main__":
    main()
