"""The warehouse: one Parquet file per table under data/warehouse/, queried with DuckDB.

Why Parquet files instead of a single .duckdb file: a DuckDB database file is rewritten as one binary
blob, so every daily run would add a full copy of it to git history. Parquet files are small,
compressed and written per table in sorted key order, so a run that changes nothing leaves the files
byte for byte identical and git records no change, and a run that adds a day only touches the tables
that changed. DuckDB queries the Parquet files directly, so nothing is lost.

Usage:
    python src/warehouse.py export --ticker AMD   # regenerate a ticker's CSVs from the tables
    python src/warehouse.py info                  # row counts and sizes per table
    python src/warehouse.py upgrade               # convert tables written before config.yaml (one time)
"""

import argparse
from pathlib import Path

import duckdb
import pandas as pd

from schema import TABLES, Table

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
WAREHOUSE = DATA / "warehouse"


def table_path(name: str, root: Path | None = None) -> Path:
    root = root or WAREHOUSE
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
        con.execute(f'INSERT INTO "{table.name}" BY NAME SELECT * FROM read_parquet(?)', [str(path)])


def _count(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> int:
    """Run a SELECT count(*) and return the number."""
    row = con.execute(sql, params or []).fetchone()
    return int(row[0]) if row else 0


def _write(con: duckdb.DuckDBPyConnection, table: Table, root: Path) -> int:
    root.mkdir(parents=True, exist_ok=True)
    order = ", ".join(f'"{k}"' for k in table.key)
    con.execute(f"""COPY (SELECT * FROM "{table.name}" ORDER BY {order})
                    TO '{table_path(table.name, root)}' (FORMAT parquet, COMPRESSION zstd)""")
    return _count(con, f'SELECT count(*) FROM "{table.name}"')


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


def upsert(name: str, df: pd.DataFrame, root: Path | None = None) -> int:
    """Insert rows; a row whose key already exists replaces the old one. Running it twice changes nothing.
    Tables with a tolerance keep the stored row when the new values differ by less than it."""
    root = root or WAREHOUSE
    table = TABLES[name]
    incoming = _align(table, df).drop_duplicates(subset=list(table.key), keep="last")
    incoming = _drop_unchanged(table, incoming, root)
    with duckdb.connect() as con:
        _load_into(con, table, root)
        con.register("incoming", incoming)
        con.execute(f'INSERT OR REPLACE INTO "{name}" SELECT * FROM incoming')
        return _write(con, table, root)


def replace(name: str, df: pd.DataFrame, ticker: str, root: Path | None = None) -> int:
    """Delete every row for the ticker, then insert the new rows (for tables recomputed in full)."""
    root = root or WAREHOUSE
    table = TABLES[name]
    incoming = _align(table, df.assign(ticker=ticker)).drop_duplicates(subset=list(table.key), keep="last")
    with duckdb.connect() as con:
        _load_into(con, table, root)
        con.execute(f'DELETE FROM "{name}" WHERE ticker = ?', [ticker])
        con.register("incoming", incoming)
        con.execute(f'INSERT INTO "{name}" SELECT * FROM incoming')
        return _write(con, table, root)


def delete_where(name: str, where: str, params: list | None = None, root: Path | None = None) -> int:
    """Delete matching rows, for example data that should never have been stored."""
    root = root or WAREHOUSE
    table = TABLES[name]
    with duckdb.connect() as con:
        _load_into(con, table, root)
        removed = _count(con, f'SELECT count(*) FROM "{name}" WHERE {where}', params)
        con.execute(f'DELETE FROM "{name}" WHERE {where}', params or [])
        _write(con, table, root)
        return removed


def read(name: str, where: str = "", params: list | None = None, root: Path | None = None) -> pd.DataFrame:
    root = root or WAREHOUSE
    path = table_path(name, root)
    if not path.exists():
        return pd.DataFrame(columns=list(TABLES[name].columns))
    order = ", ".join(f'"{k}"' for k in TABLES[name].key)
    sql = f"SELECT * FROM read_parquet(?) {('WHERE ' + where) if where else ''} ORDER BY {order}"
    with duckdb.connect() as con:
        df = con.execute(sql, [str(path)] + (params or [])).df()
    # a file written before a column was added to the schema comes back with that column empty
    for col in TABLES[name].columns:
        if col not in df:
            df[col] = None
    return df


def connect(root: Path | None = None) -> duckdb.DuckDBPyConnection:
    """An in-memory DuckDB connection with a view per table, for ad hoc SQL."""
    root = root or WAREHOUSE
    con = duckdb.connect()
    for name in TABLES:
        path = table_path(name, root)
        if path.exists():
            con.execute(f"CREATE VIEW \"{name}\" AS SELECT * FROM read_parquet('{path}')")
    return con


# CSV views of the tables, written to each ticker's data_dir, so scripts and readers keep working


def prices_wide(ticker: str, root: Path | None = None) -> pd.DataFrame:
    root = root or WAREHOUSE
    df = read("prices", "ticker = ?", [ticker], root).drop(columns="ticker")
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")


def closes_wide(root: Path | None = None, tickers: list[str] | None = None) -> pd.DataFrame:
    root = root or WAREHOUSE
    df = read("market_closes", root=root)
    if df.empty:
        return pd.DataFrame()
    if tickers:
        df = df[df["ticker"].isin(tickers)]
    wide = df.pivot(index="date", columns="ticker", values="close")
    wide.index = pd.to_datetime(wide.index)
    wide.index.name = "date"
    cols = [t for t in (tickers or list(wide.columns)) if t in wide.columns]
    return wide[cols].dropna(how="any")


def closes_long(closes: pd.DataFrame) -> pd.DataFrame:
    long = closes.reset_index().melt(id_vars="date", var_name="ticker", value_name="close")
    long["date"] = pd.to_datetime(long["date"]).dt.date
    return long.dropna(subset=["close"])


FILINGS_CSV_COLUMNS = [
    "filing_date",
    "accepted_time_et",
    "after_close",
    "form",
    "items",
    "item_names",
    "description",
    "accession",
    "url",
]


def monthly_summary_wide(ticker: str, root: Path | None = None) -> pd.DataFrame:
    """The summary rows for one ticker, with each comparison symbol's return as a {SYMBOL}_return_pct column."""
    root = root or WAREHOUSE
    summary = read("monthly_summary", "ticker = ?", [ticker], root)
    returns = read("monthly_returns", "ticker = ?", [ticker], root)
    if summary.empty or returns.empty:
        return summary
    wide = returns.pivot(index="month", columns="symbol", values="return_pct")
    wide.columns = [f"{c}_return_pct" for c in wide.columns]
    out = summary.merge(wide, left_on="month", right_index=True, how="left")
    core = [
        c
        for c in summary.columns
        if c
        not in (
            "sector_return_pct",
            "market_return_pct",
            "stock_minus_sector_pct",
            "stock_minus_market_pct",
            "beta_vs_market",
            "corr_vs_market",
            "vol_regime",
        )
    ]
    tail = [
        "sector_return_pct",
        "market_return_pct",
        "stock_minus_sector_pct",
        "stock_minus_market_pct",
        "beta_vs_market",
        "corr_vs_market",
        "vol_regime",
    ]
    return out[core + list(wide.columns) + tail]


def export_csvs(cfg, root: Path | None = None) -> list[str]:
    """Write the ticker's CSV views into its data_dir."""
    root = root or WAREHOUSE
    cfg.ensure_dirs()
    written = []

    def save(df: pd.DataFrame, name: str, index: bool = False) -> None:
        if not df.empty:
            df.to_csv(cfg.path(name), index=index)
            written.append(name)

    if table_path("prices", root).exists():
        save(prices_wide(cfg.symbol, root), "prices.csv", index=True)
    if table_path("market_closes", root).exists():
        save(closes_wide(root, cfg.market_tickers).round(4), "market_closes.csv", index=True)
    if table_path("filings", root).exists():
        f = read("filings", "ticker = ?", [cfg.symbol], root)
        save(f.sort_values("filing_date")[FILINGS_CSV_COLUMNS] if not f.empty else f, "filings.csv")
    if table_path("event_study", root).exists():
        es = read("event_study", "ticker = ?", [cfg.symbol], root).drop(columns="ticker")
        save(es.sort_values(["day0", "kind"], ascending=[True, False]) if not es.empty else es, "event_study.csv")
    if table_path("monthly_summary", root).exists():
        save(monthly_summary_wide(cfg.symbol, root), "monthly_summary.csv")
    return written


def sync_events(cfg, root: Path | None = None) -> int:
    """Replace the ticker's rows in the events table with its events file."""
    root = root or WAREHOUSE
    if not cfg.events.exists():
        return 0
    ev = pd.read_csv(cfg.events)
    ev["date"] = pd.to_datetime(ev["date"]).dt.date  # works for an empty file too
    if "after_close" not in ev:
        ev["after_close"] = False
    ev["after_close"] = ev["after_close"].astype(str).str.lower().isin(["true", "1", "yes"])
    return replace("events", ev, cfg.symbol, root)


# One time upgrade of tables written before config.yaml existed (NVDA only, NVDA specific column names)
LEGACY_EVENT_RENAMES = {f"nvda_{h}d_pct": f"stock_{h}d_pct" for h in (0, 3, 10)}


def upgrade(root: Path | None = None, legacy_ticker: str | None = None) -> list[str]:
    """Convert legacy tables in place. Safe to run more than once: tables already upgraded are skipped."""
    root = root or WAREHOUSE
    import config

    legacy_ticker = legacy_ticker or config.get().symbol
    done = []
    with duckdb.connect() as con:

        def cols(name):
            path = table_path(name, root)
            return (
                [r[0] for r in con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(path)]).fetchall()]
                if path.exists()
                else []
            )

        fc = cols("filings")
        if fc and "ticker" not in fc:
            df = con.execute("SELECT * FROM read_parquet(?)", [str(table_path("filings", root))]).df()
            table_path("filings", root).unlink()
            upsert("filings", df.assign(ticker=legacy_ticker), root)
            done.append("filings: added ticker")

        ec = cols("event_study")
        if any(c in ec for c in LEGACY_EVENT_RENAMES):
            df = con.execute("SELECT * FROM read_parquet(?)", [str(table_path("event_study", root))]).df()
            table_path("event_study", root).unlink()
            df = df.rename(columns=LEGACY_EVENT_RENAMES)
            for t, part in df.groupby("ticker"):
                replace("event_study", part, t, root)
            done.append("event_study: nvda_ columns renamed to stock_")

        mc = cols("monthly_summary")
        if "nvda_minus_SMH_pct" in mc:
            df = con.execute("SELECT * FROM read_parquet(?)", [str(table_path("monthly_summary", root))]).df()
            symbols = [
                c[: -len("_return_pct")] for c in df.columns if c.endswith("_return_pct") and c != "month_return_pct"
            ]
            returns = df.melt(
                id_vars=["ticker", "month"],
                value_vars=[f"{s}_return_pct" for s in symbols],
                var_name="symbol",
                value_name="return_pct",
            ).dropna(subset=["return_pct"])
            returns["symbol"] = returns["symbol"].str.replace("_return_pct", "", regex=False)
            df = df.assign(
                sector="SMH", sector_return_pct=df["SMH_return_pct"], market_return_pct=df["SPY_return_pct"]
            ).rename(
                columns={
                    "nvda_minus_SMH_pct": "stock_minus_sector_pct",
                    "nvda_minus_SPY_pct": "stock_minus_market_pct",
                    "beta_vs_SPY": "beta_vs_market",
                    "corr_vs_SPY": "corr_vs_market",
                }
            )
            df = df.drop(columns=[f"{s}_return_pct" for s in symbols])
            df.loc[df["sector_return_pct"].isna(), "sector"] = None
            table_path("monthly_summary", root).unlink()
            upsert("monthly_summary", df, root)
            upsert("monthly_returns", returns, root)
            done.append("monthly_summary: split peer returns into monthly_returns")
    return done


def info(root: Path | None = None) -> pd.DataFrame:
    root = root or WAREHOUSE
    rows = []
    for name, t in TABLES.items():
        path = table_path(name, root)
        df = read(name, root=root) if path.exists() else pd.DataFrame()
        tickers = ", ".join(sorted(df["ticker"].dropna().unique())) if "ticker" in df and not df.empty else ""
        rows.append(
            {
                "table": name,
                "rows": len(df),
                "kb": round(path.stat().st_size / 1024, 1) if path.exists() else 0,
                "tickers": tickers,
                "key": ", ".join(t.key),
                "mode": t.mode,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    import config

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["export", "info", "upgrade"])
    p.add_argument("--ticker", help="Ticker in config.yaml (default: default_ticker)")
    args = p.parse_args()
    if args.command == "upgrade":
        print(upgrade() or "Nothing to upgrade")
    elif args.command == "export":
        print("Wrote", ", ".join(export_csvs(config.get(args.ticker))))
    print(info().to_string(index=False))


if __name__ == "__main__":
    main()
