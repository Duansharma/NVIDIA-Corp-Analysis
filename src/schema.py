"""Table definitions for the warehouse.

Each table is stored as one Parquet file in data/warehouse/<name>.parquet and queried with DuckDB.
`key` is the primary key used for upserts; `mode` says how each run writes to the table:

    upsert   new rows are added, rows with an existing key are replaced (history is kept)
    replace  all rows for the given ticker are replaced (the table is recomputed in full each run)
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Table:
    name: str
    columns: dict[str, str]  # column name -> DuckDB type, in storage order
    key: tuple[str, ...]
    mode: str = "upsert"
    description: str = ""
    # Relative change below which an existing numeric value is kept as is (0 means any change counts).
    # Yahoo revises adjusted prices by about 0.0001% from day to day; real corrections such as
    # dividend adjustments are far larger.
    tolerance: float = 0.0

    def ddl(self, name: str | None = None) -> str:
        cols = ",\n  ".join(f'"{c}" {t}' for c, t in self.columns.items())
        pk = ", ".join(f'"{k}"' for k in self.key)
        return f'CREATE TABLE "{name or self.name}" (\n  {cols},\n  PRIMARY KEY ({pk})\n)'


PCT = "DOUBLE"
HORIZONS = (0, 3, 10)


def _event_columns() -> list[str]:
    from config import settings

    cols = []
    for h in HORIZONS:
        cols.append(f"stock_{h}d_pct")
        cols += [f"abn_vs_{b}_{h}d_pct" for b in settings()["event_benchmarks"]]
    return cols


EVENT_COLUMNS = _event_columns()


def _market_model_columns() -> dict[str, str]:
    """Market model results, fitted against the sector and against the market benchmark."""
    cols = {}
    for k in ("sector", "market"):
        cols[f"mm_{k}_alpha_pct"] = "DOUBLE"
        cols[f"mm_{k}_beta"] = "DOUBLE"
        cols[f"mm_{k}_n"] = "INTEGER"
        for h in HORIZONS:
            cols[f"mm_{k}_car_{h}d_pct"] = PCT
            cols[f"mm_{k}_t_{h}d"] = "DOUBLE"
            cols[f"mm_{k}_sig_{h}d"] = "BOOLEAN"
    return cols


MARKET_MODEL_COLUMNS = _market_model_columns()

TABLES: dict[str, Table] = {
    t.name: t
    for t in [
        Table(
            "prices",
            {
                "ticker": "VARCHAR",
                "date": "DATE",
                "open": "DOUBLE",
                "high": "DOUBLE",
                "low": "DOUBLE",
                "close": "DOUBLE",
                "adj_close": "DOUBLE",
                "volume": "BIGINT",
            },
            key=("ticker", "date"),
            description="Daily OHLCV for the tracked stock",
            tolerance=5e-6,
        ),
        Table(
            "market_closes",
            {"date": "DATE", "ticker": "VARCHAR", "close": "DOUBLE"},
            key=("date", "ticker"),
            description="Daily adjusted closes for the stock, benchmarks and peers, in long format",
            tolerance=5e-6,
        ),
        Table(
            "events",
            {
                "ticker": "VARCHAR",
                "date": "DATE",
                "short": "VARCHAR",
                "event": "VARCHAR",
                "source": "VARCHAR",
                "after_close": "BOOLEAN",
            },
            key=("ticker", "date", "short"),
            mode="replace",
            description="Hand curated news events, synced from data/events.csv",
        ),
        Table(
            "filings",
            {
                "accession": "VARCHAR",
                "ticker": "VARCHAR",
                "filing_date": "DATE",
                "accepted_time_et": "VARCHAR",
                "after_close": "BOOLEAN",
                "form": "VARCHAR",
                "items": "VARCHAR",
                "item_names": "VARCHAR",
                "description": "VARCHAR",
                "url": "VARCHAR",
            },
            key=("accession",),
            description="SEC filings from EDGAR",
        ),
        Table(
            "event_study",
            {
                "ticker": "VARCHAR",
                "event_date": "DATE",
                "day0": "DATE",
                "label": "VARCHAR",
                "kind": "VARCHAR",
                "detail": "VARCHAR",
                "source": "VARCHAR",
                **{c: PCT for c in EVENT_COLUMNS},
                "same_day_as_news": "BOOLEAN",
                **MARKET_MODEL_COLUMNS,
            },
            key=("ticker", "event_date", "kind", "label"),
            mode="replace",
            description="Reaction to each event: raw (stock_), market adjusted (abn_vs_) and market model (mm_)",
        ),
        Table(
            "monthly_summary",
            {
                "ticker": "VARCHAR",
                "month": "VARCHAR",
                "complete": "BOOLEAN",
                "trading_days": "INTEGER",
                "start_price": "DOUBLE",
                "end_price": "DOUBLE",
                "month_return_pct": PCT,
                "high_close": "DOUBLE",
                "low_close": "DOUBLE",
                "max_drawdown_pct": PCT,
                "best_day": "DATE",
                "best_day_pct": PCT,
                "worst_day": "DATE",
                "worst_day_pct": PCT,
                "avg_abs_daily_move_pct": PCT,
                "realized_vol_annual_pct": PCT,
                "big_move_days": "INTEGER",
                "total_volume": "BIGINT",
                "sector": "VARCHAR",
                "sector_return_pct": PCT,
                "market_return_pct": PCT,
                "stock_minus_sector_pct": PCT,
                "stock_minus_market_pct": PCT,
                "beta_vs_market": "DOUBLE",
                "corr_vs_market": "DOUBLE",
                "vol_regime": "VARCHAR",
                "next_month_vol_naive_pct": PCT,
                "next_month_vol_garch_pct": PCT,
                "next_month_vol_ridge_pct": PCT,
            },
            key=("ticker", "month"),
            description="One row per ticker and month",
        ),
        Table(
            "volatility_regimes",
            {
                "ticker": "VARCHAR",
                "month": "VARCHAR",
                "trading_days": "INTEGER",
                "realized_vol_annual_pct": PCT,
                "return_pct": PCT,
                "complete": "BOOLEAN",
                "regime": "VARCHAR",
                "next_1m_return_pct": PCT,
                "next_3m_return_pct": PCT,
            },
            key=("ticker", "month"),
            mode="replace",
            description="Monthly realized volatility labeled calm, normal or stressed, and what followed",
        ),
        Table(
            "drawdowns",
            {
                "ticker": "VARCHAR",
                "peak_date": "DATE",
                "peak_close": "DOUBLE",
                "trough_date": "DATE",
                "trough_close": "DOUBLE",
                "depth_pct": PCT,
                "days_to_trough": "INTEGER",
                "recovery_date": "DATE",
                "days_to_recover": "INTEGER",
                "total_days": "INTEGER",
                "status": "VARCHAR",
            },
            key=("ticker", "peak_date"),
            mode="replace",
            description="Every drawdown of 10% or more: peak, trough, depth, time to trough and to recover",
        ),
        Table(
            "earnings_reactions",
            {
                "ticker": "VARCHAR",
                "filing_date": "DATE",
                "accepted_time_et": "VARCHAR",
                "day0": "DATE",
                "quarter": "VARCHAR",
                "raw_1d_pct": PCT,
                "raw_3d_pct": PCT,
                "sector_1d_pct": PCT,
                "sector_3d_pct": PCT,
                "abn_1d_pct": PCT,
                "abn_3d_pct": PCT,
                "mm_beta": "DOUBLE",
                "mm_n": "INTEGER",
                "mm_car_1d_pct": PCT,
                "mm_t_1d": "DOUBLE",
                "mm_sig_1d": "BOOLEAN",
                "mm_car_3d_pct": PCT,
                "mm_t_3d": "DOUBLE",
                "mm_sig_3d": "BOOLEAN",
            },
            key=("ticker", "filing_date"),
            mode="replace",
            description="Reaction to every quarterly earnings release, next session and 3 days, raw and abnormal",
        ),
        Table(
            "intraday_bars",
            {
                "ticker": "VARCHAR",
                "ts": "TIMESTAMP",
                "session_date": "DATE",
                "interval": "VARCHAR",
                "session": "VARCHAR",
                "open": "DOUBLE",
                "high": "DOUBLE",
                "low": "DOUBLE",
                "close": "DOUBLE",
                "volume": "BIGINT",
            },
            key=("ticker", "interval", "ts"),
            description="Intraday bars (New York time, premarket to after hours) for the sessions around each event, kept after Yahoo ages them out",
        ),
        Table(
            "intraday_reactions",
            {
                "ticker": "VARCHAR",
                "event_date": "DATE",
                "label": "VARCHAR",
                "after_close": "BOOLEAN",
                "day0": "DATE",
                "interval": "VARCHAR",
                "prev_close": "DOUBLE",
                "gap_pct": PCT,
                "premarket_pct": PCT,
                "after_hours_pct": PCT,
                "first15_pct": PCT,
                "first60_pct": PCT,
                "day_pct": PCT,
                "share_15_pct": PCT,
                "share_60_pct": PCT,
            },
            key=("ticker", "event_date", "label"),
            mode="replace",
            description="How fast each event's move happened: the gap, first 15 and 60 minutes, premarket and after hours",
        ),
        Table(
            "sector_comparison",
            {
                "month": "VARCHAR",
                "ticker": "VARCHAR",
                "month_return_pct": PCT,
                "vs_sector_pct": PCT,
                "vs_anchor_pct": PCT,
                "corr_month": "DOUBLE",
                "corr_before": "DOUBLE",
                "beta_to_anchor": "DOUBLE",
                "max_drawdown_pct": PCT,
                "sector_return_pct": PCT,
            },
            key=("month", "ticker"),
            description="Each chip stock's month against SMH and NVDA: return, correlation and beta with NVDA",
        ),
        Table(
            "sector_event_moves",
            {
                "month": "VARCHAR",
                "event_date": "DATE",
                "day0": "DATE",
                "event": "VARCHAR",
                "ticker": "VARCHAR",
                "move_pct": PCT,
                "abnormal_vs_sector_pct": PCT,
                "sector_move_pct": PCT,
                "market_move_pct": PCT,
            },
            key=("month", "day0", "event", "ticker"),
            description="Every chip stock's day 0 move on NVIDIA's event days",
        ),
        Table(
            "vol_forecasts",
            {
                "ticker": "VARCHAR",
                "origin_month": "VARCHAR",
                "target_month": "VARCHAR",
                "model": "VARCHAR",
                "forecast_vol_pct": PCT,
                "actual_vol_pct": PCT,
                "error_pct": PCT,
                "forecast_regime": "VARCHAR",
                "actual_regime": "VARCHAR",
                "live": "BOOLEAN",
            },
            key=("ticker", "target_month", "model"),
            mode="replace",
            description="Walk forward forecasts of next month's realized volatility (naive, GARCH, ridge) and the outcome",
        ),
        Table(
            "vol_forecast_scores",
            {
                "ticker": "VARCHAR",
                "model": "VARCHAR",
                "months": "INTEGER",
                "first_target": "VARCHAR",
                "last_target": "VARCHAR",
                "rmse": "DOUBLE",
                "mae": "DOUBLE",
                "bias": "DOUBLE",
                "regime_hit_pct": PCT,
                "rmse_vs_naive": "DOUBLE",
                "mae_vs_naive": "DOUBLE",
                "dm_p_vs_naive": "DOUBLE",
            },
            key=("ticker", "model"),
            mode="replace",
            description="Backtest scores of the volatility forecasts against the naive baseline",
        ),
        Table(
            "monthly_returns",
            {"ticker": "VARCHAR", "month": "VARCHAR", "symbol": "VARCHAR", "return_pct": PCT},
            key=("ticker", "month", "symbol"),
            description="Each comparison symbol's return in the month, from the point of view of ticker",
        ),
    ]
}
