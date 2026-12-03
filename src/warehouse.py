"""The warehouse: one Parquet file per table under data/warehouse/, queried with DuckDB.

Why Parquet files instead of a single .duckdb file: a DuckDB database file is rewritten as one binary
blob, so every daily run would add a full copy of it to git history. Parquet files are small,
compressed and written per table in sorted key order, so a run that changes nothing leaves the files
byte for byte identical and git records no change, and a run that adds a day only touches the tables
that changed. DuckDB queries the Parquet files directly, so nothing is lost.

Usage:
    python src/warehouse.py migrate      # load the existing CSVs into the warehouse (one time)
    python src/warehouse.py export       # regenerate the legacy CSVs from the tables
    python src/warehouse.py info         # row counts and date ranges per table
"""

import argparse
from pathlib import Path

import duckdb
import pandas as pd

from schema import TABLES, Table

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
WAREHOUSE = DATA / "warehouse"


def table_path(name: str, root: Path = WAREHOUSE) -> Path:
    return root / f"{name}.parquet"


def _align(table: Table, df: pd.DataFrame) -> pd.DataFrame:
    """Match the DataFrame to the table's columns: missing columns become NULL, unknown ones stop the load."""
    extra = [c for c in df.columns if c not in table.columns]
    if extra:
        raise ValueError(f"{table.name}: columns not in schema: {extra}. Add them to src/schema.py.")
    out = df.copy()
    for col in table.columns:
        if col not in out:
            out[col] = None
    return out[list(table.columns)]


def _load_into(con: duckdb.DuckDBPyConnection, table: Table, root: Path) -> None:
    con.execute(table.ddl())
    path = table_path(table.name, root)
    if path.exists():
        con.execute(f'INSERT INTO "{table.name}" SELECT * FROM read_parquet(?)', [str(path)])


def _write(con: duckdb.DuckDBPyConnection, table: Table, root: Path) -> int:
    root.mkdir(parents=True, exist_ok=True)
    order = ", ".join(f'"{k}"' for k in table.key)
    con.execute(f"""COPY (SELECT * FROM "{table.name}" ORDER BY {order})
                    TO '{table_path(table.name, root)}' (FORMAT parquet, COMPRESSION zstd)""")
    return con.execute(f'SELECT count(*) FROM "{table.name}"').fetchone()[0]


def _drop_unchanged(table: Table, incoming: pd.DataFrame, root: Path) -> pd.DataFrame:
    """Remove incoming rows that match the stored row within the table's tolerance."""
    path = table_path(table.name, root)
    if not table.tolerance or not path.exists() or incoming.empty:
        return incoming
    existing = read(table.name, root=root)
    key = list(table.key)
    for k in key:  # compare keys with matching types
        if table.columns[k] == "DATE":
            existing[k] = pd.to_datetime(existing[k]).dt.date
            incoming[k] = pd.to_datetime(incoming[k]).dt.date
    merged = incoming.merge(existing, on=key, how="left", suffixes=("", "_old"), indicator=True)
    changed = merged["_merge"] == "left_only"
    for col, typ in table.columns.items():
        if col in key:
            continue
        new, old = merged[col], merged[f"{col}_old"]
        if typ == "DOUBLE":
            n, o = pd.to_numeric(new), pd.to_numeric(old)
            diff = (n - o).abs() > table.tolerance * o.abs().clip(lower=1e-9)
            changed |= diff.fillna(n.isna() != o.isna())
        else:
            changed |= ~((new == old) | (new.isna() & old.isna()))
    return incoming[changed.to_numpy()]


def upsert(name: str, df: pd.DataFrame, root: Path = WAREHOUSE) -> int:
    """Insert rows; a row whose key already exists replaces the old one. Running it twice changes nothing.
    Tables with a tolerance keep the stored row when the new values differ by less than it."""
    table = TABLES[name]
    incoming = _align(table, df).drop_duplicates(subset=list(table.key), keep="last")
    incoming = _drop_unchanged(table, incoming, root)
    with duckdb.connect() as con:
        _load_into(con, table, root)
        con.register("incoming", incoming)
        con.execute(f'INSERT OR REPLACE INTO "{name}" SELECT * FROM incoming')
        return _write(con, table, root)


def replace(name: str, df: pd.DataFrame, ticker: str, root: Path = WAREHOUSE) -> int:
    """Delete every row for the ticker, then insert the new rows (for tables recomputed in full)."""
    table = TABLES[name]
    incoming = _align(table, df.assign(ticker=ticker)).drop_duplicates(subset=list(table.key), keep="last")
    with duckdb.connect() as con:
        _load_into(con, table, root)
        con.execute(f'DELETE FROM "{name}" WHERE ticker = ?', [ticker])
        con.register("incoming", incoming)
        con.execute(f'INSERT INTO "{name}" SELECT * FROM incoming')
        return _write(con, table, root)


def delete_where(name: str, where: str, params: list | None = None, root: Path = WAREHOUSE) -> int:
    """Delete matching rows, for example data that should never have been stored."""
    table = TABLES[name]
    with duckdb.connect() as con:
        _load_into(con, table, root)
        removed = con.execute(f'SELECT count(*) FROM "{name}" WHERE {where}', params or []).fetchone()[0]
        con.execute(f'DELETE FROM "{name}" WHERE {where}', params or [])
        _write(con, table, root)
        return removed


def read(name: str, where: str = "", params: list | None = None, root: Path = WAREHOUSE) -> pd.DataFrame:
    path = table_path(name, root)
    if not path.exists():
        return pd.DataFrame(columns=list(TABLES[name].columns))
    order = ", ".join(f'"{k}"' for k in TABLES[name].key)
    sql = f"SELECT * FROM read_parquet(?) {('WHERE ' + where) if where else ''} ORDER BY {order}"
    with duckdb.connect() as con:
        return con.execute(sql, [str(path)] + (params or [])).df()


def connect(root: Path = WAREHOUSE) -> duckdb.DuckDBPyConnection:
    """An in-memory DuckDB connection with a view per table, for ad hoc SQL."""
    con = duckdb.connect()
    for name in TABLES:
        path = table_path(name, root)
        if path.exists():
            con.execute(f"CREATE VIEW \"{name}\" AS SELECT * FROM read_parquet('{path}')")
    return con


# Legacy CSV views of the tables, so existing scripts, charts and readers keep working

def prices_wide(ticker: str = "NVDA", root: Path = WAREHOUSE) -> pd.DataFrame:
    df = read("prices", "ticker = ?", [ticker], root).drop(columns="ticker")
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")


def closes_wide(root: Path = WAREHOUSE, tickers: list[str] | None = None) -> pd.DataFrame:
    df = read("market_closes", root=root)
    if df.empty:
        return pd.DataFrame()
    wide = df.pivot(index="date", columns="ticker", values="close")
    wide.index = pd.to_datetime(wide.index)
    wide.index.name = "date"
    cols = [t for t in (tickers or list(wide.columns)) if t in wide.columns]
    return wide[cols].dropna(how="any")


def closes_long(closes: pd.DataFrame) -> pd.DataFrame:
    long = closes.reset_index().melt(id_vars="date", var_name="ticker", value_name="close")
    long["date"] = pd.to_datetime(long["date"]).dt.date
    return long.dropna(subset=["close"])


def export_csvs(root: Path = WAREHOUSE, data: Path = DATA) -> list[str]:
    written = []
    if table_path("prices", root).exists():
        prices_wide("NVDA", root).to_csv(data / "prices.csv")
        written.append("prices.csv")
    if table_path("market_closes", root).exists():
        from market_data import TICKERS
        closes_wide(root, TICKERS).round(4).to_csv(data / "market_closes.csv")
        written.append("market_closes.csv")
    if table_path("filings", root).exists():
        cols = ["filing_date", "accepted_time_et", "after_close", "form", "items", "item_names",
                "description", "accession", "url"]
        read("filings", root=root).sort_values("filing_date")[cols].to_csv(data / "filings.csv", index=False)
        written.append("filings.csv")
    if table_path("event_study", root).exists():
        es = read("event_study", "ticker = 'NVDA'", root=root).drop(columns="ticker")
        es.sort_values(["day0", "kind"], ascending=[True, False]).to_csv(data / "event_study.csv", index=False)
        written.append("event_study.csv")
    if table_path("monthly_summary", root).exists():
        read("monthly_summary", root=root).to_csv(data / "monthly_summary.csv", index=False)
        written.append("monthly_summary.csv")
    return written


def sync_events(events_csv: Path = DATA / "events.csv", ticker: str = "NVDA", root: Path = WAREHOUSE) -> int:
    if not events_csv.exists():
        return 0
    ev = pd.read_csv(events_csv, parse_dates=["date"])
    ev["date"] = ev["date"].dt.date
    if "after_close" not in ev:
        ev["after_close"] = False
    ev["after_close"] = ev["after_close"].astype(str).str.lower().isin(["true", "1", "yes"])
    return replace("events", ev, ticker, root)


def migrate(data: Path = DATA, root: Path = WAREHOUSE) -> dict:
    """Load the existing CSV outputs into the warehouse. Safe to run more than once."""
    counts = {}
    if (data / "prices.csv").exists():
        p = pd.read_csv(data / "prices.csv", parse_dates=["date"])
        p["date"] = p["date"].dt.date
        counts["prices"] = upsert("prices", p.assign(ticker="NVDA"), root)
    if (data / "market_closes.csv").exists():
        mc = pd.read_csv(data / "market_closes.csv", index_col="date", parse_dates=True)
        counts["market_closes"] = upsert("market_closes", closes_long(mc), root)
    counts["events"] = sync_events(data / "events.csv", "NVDA", root)
    if (data / "filings.csv").exists():
        f = pd.read_csv(data / "filings.csv", dtype={"items": str, "item_names": str, "accepted_time_et": str})
        f["filing_date"] = pd.to_datetime(f["filing_date"]).dt.date
        counts["filings"] = upsert("filings", f, root)
    if (data / "event_study.csv").exists():
        es = pd.read_csv(data / "event_study.csv", parse_dates=["event_date", "day0"])
        es["event_date"], es["day0"] = es["event_date"].dt.date, es["day0"].dt.date
        counts["event_study"] = replace("event_study", es, "NVDA", root)
    if (data / "monthly_summary.csv").exists():
        ms = pd.read_csv(data / "monthly_summary.csv", dtype={"month": str})
        counts["monthly_summary"] = upsert("monthly_summary", ms, root)
    return counts


def info(root: Path = WAREHOUSE) -> pd.DataFrame:
    rows = []
    for name, t in TABLES.items():
        path = table_path(name, root)
        n = len(read(name, root=root)) if path.exists() else 0
        size = path.stat().st_size if path.exists() else 0
        rows.append({"table": name, "rows": n, "kb": round(size / 1024, 1), "key": ", ".join(t.key),
                     "mode": t.mode})
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["migrate", "export", "info"])
    args = p.parse_args()
    if args.command == "migrate":
        print(migrate())
    elif args.command == "export":
        print("Wrote", ", ".join(export_csvs()))
    print(info().to_string(index=False))


if __name__ == "__main__":
    main()
