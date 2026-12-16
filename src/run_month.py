"""Run the analysis for any month (or a range of months) and store the results.

Each month gets its own folder under the ticker's data_dir (config.yaml), and one summary row per
ticker and month is kept in the warehouse. For NVDA, data_dir is data/:

    data/months/2026-11/prices.csv      daily OHLCV for the month
    data/months/2026-11/analysis.csv    daily % change, drawdown, volatility
    data/months/2026-11/big_moves.csv   days with |move| >= threshold, matched to events
    data/months/2026-11/chart.png       price and daily % chart with events marked
    data/months/2026-11/summary.json    the month's headline numbers and comparison returns
    data/months/2026-11/relative.csv    daily returns, rolling beta and correlation vs market and sector
    data/months/2026-11/event_study.csv events whose day 0 falls in the month, with abnormal returns
    data/monthly_summary.csv            one row per month (rerunning a month replaces its row)

Usage:
    python src/run_month.py --month 2026-11
    python src/run_month.py --month 2026-11 --ticker AMD   # data/tickers/AMD/months/2026-11/
    python src/run_month.py --month current          # month to date
    python src/run_month.py --month previous         # last full month
    python src/run_month.py --from 2025-01 --to 2026-11
    python src/run_month.py --month 2026-11 --prices-file data/sample_nov2026.csv   # offline
    python src/run_month.py --month 2026-11 --market-file data/market_closes.csv    # saved peer closes
"""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import config
from analyze import add_metrics, big_moves, load_events, plot
from compare import beta, relative_performance
from event_study import event_study, load_event_list

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SUMMARY_CSV = config.get().path("monthly_summary.csv")
# Extra calendar days fetched before the month: gives the prior close for day 1's % change
# and enough history to warm up the 20 day volatility.
WARMUP_DAYS = 45
# Peer closes need more history: the rolling 60 trading day beta and correlation
MARKET_WARMUP_DAYS = 120


def parse_month(value: str, today: date | None = None) -> pd.Period:
    today = today or date.today()
    if value == "current":
        return pd.Period(today, freq="M")
    if value == "previous":
        return pd.Period(today, freq="M") - 1
    return pd.Period(value, freq="M")


def month_range(start: pd.Period, end: pd.Period) -> list[pd.Period]:
    if end < start:
        raise SystemExit(f"--to ({end}) is before --from ({start})")
    return list(pd.period_range(start, end, freq="M"))


def load_prices(prices_file: str | None, ticker: str, start: date, end: date) -> pd.DataFrame:
    if prices_file:
        return pd.read_csv(prices_file, index_col="date", parse_dates=True).sort_index()
    from fetch_prices import fetch_prices  # imported here so offline runs don't need yfinance

    return fetch_prices(ticker, start.isoformat(), end.isoformat())


def summarize(
    month: pd.Period, ticker: str, full: pd.DataFrame, view: pd.DataFrame, threshold: float, today: date
) -> dict:
    before = full.loc[: month.start_time - pd.Timedelta(days=1), "close"]
    start_price = float(before.iloc[-1]) if not before.empty else float(view["close"].iloc[0])
    end_price = float(view["close"].iloc[-1])
    month_high = view["close"].cummax()
    max_dd = float(((view["close"] / month_high - 1) * 100).min())
    pct = view["daily_pct"].dropna()
    rets = pct / 100

    return {
        "ticker": ticker,
        "month": str(month),
        "complete": bool(month.end_time.date() < today),
        "trading_days": len(view),
        "start_price": round(start_price, 2),
        "end_price": round(end_price, 2),
        "month_return_pct": round((end_price / start_price - 1) * 100, 2),
        "high_close": round(float(view["close"].max()), 2),
        "low_close": round(float(view["close"].min()), 2),
        "max_drawdown_pct": round(max_dd, 2),
        "best_day": str(pct.idxmax().date()) if not pct.empty else None,
        "best_day_pct": round(float(pct.max()), 2) if not pct.empty else None,
        "worst_day": str(pct.idxmin().date()) if not pct.empty else None,
        "worst_day_pct": round(float(pct.min()), 2) if not pct.empty else None,
        "avg_abs_daily_move_pct": round(float(pct.abs().mean()), 2) if not pct.empty else None,
        "realized_vol_annual_pct": round(float(rets.std() * np.sqrt(252) * 100), 1) if rets.size > 1 else None,
        "big_move_days": int((pct.abs() >= threshold).sum()),
        "total_volume": int(view["volume"].sum()) if "volume" in view and view["volume"].notna().any() else None,
    }


def _warehouse_root(out_root: Path) -> Path:
    """The shared warehouse for output inside the repo's data folder; a private one anywhere else
    (tests and scratch runs never touch the real tables)."""
    import warehouse

    try:
        out_root.resolve().relative_to(warehouse.WAREHOUSE.resolve().parent)
        return warehouse.WAREHOUSE
    except ValueError:
        return out_root / "warehouse"


def upsert_summary(
    row: dict, path: Path = SUMMARY_CSV, returns: dict | None = None, root: Path | None = None
) -> pd.DataFrame:
    """Upsert the month into the warehouse tables, then write the CSV view from them."""
    import warehouse

    root = root or _warehouse_root(path.parent)
    warehouse.upsert("monthly_summary", pd.DataFrame([row]), root)
    if returns:
        warehouse.upsert(
            "monthly_returns",
            pd.DataFrame(
                [
                    {"ticker": row["ticker"], "month": row["month"], "symbol": s, "return_pct": r}
                    for s, r in returns.items()
                ]
            ),
            root,
        )
    table = warehouse.monthly_summary_wide(row["ticker"], root)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


def market_stats(
    month: pd.Period, market: pd.DataFrame, sector: str = "SMH", market_bench: str = "SPY"
) -> tuple[dict, dict]:
    """The stock (first column) against its sector and the market for the month, plus every
    comparison symbol's return. Returns (summary fields, {symbol: return_pct})."""
    stock = market.columns[0]
    upto = market.loc[: month.end_time]
    before = upto.loc[: month.start_time - pd.Timedelta(days=1)]
    inside = upto.loc[month.start_time :]
    if inside.empty:
        return {}, {}
    base = before.iloc[-1] if not before.empty else inside.iloc[0]
    returns = {t: round(float((inside[t].iloc[-1] / base[t] - 1) * 100), 2) for t in market.columns if t != stock}
    stock_ret = float((inside[stock].iloc[-1] / base[stock] - 1) * 100)
    fields = {
        "sector": sector if sector in returns else None,
        "sector_return_pct": returns.get(sector),
        "market_return_pct": returns.get(market_bench),
    }
    if sector in returns:
        fields["stock_minus_sector_pct"] = round(stock_ret - returns[sector], 2)
    if market_bench in returns:
        fields["stock_minus_market_pct"] = round(stock_ret - returns[market_bench], 2)
    rets = upto.pct_change().loc[month.start_time :]
    if market_bench in rets and len(rets) > 2:
        fields["beta_vs_market"] = round(beta(rets[stock], rets[market_bench]), 2)
        fields["corr_vs_market"] = round(float(rets[stock].corr(rets[market_bench])), 2)
    return fields, returns


def run_month(
    month: pd.Period,
    ticker: str,
    prices: pd.DataFrame,
    events: pd.DataFrame | None,
    threshold: float,
    out_root: Path = DATA,
    today: date | None = None,
    market: pd.DataFrame | None = None,
    event_list: pd.DataFrame | None = None,
    sector: str = "SMH",
    market_bench: str = "SPY",
    warehouse_root: Path | None = None,
) -> dict | None:
    """out_root is the ticker's data_dir; months go in out_root/months/YYYY-MM."""
    today = today or date.today()
    full = add_metrics(prices.dropna(subset=["close"]).loc[: month.end_time])
    view = full.loc[month.start_time : month.end_time]
    if view.empty:
        print(f"{ticker} {month}: no trading days in the data, skipped")
        return None

    folder = out_root / "months" / str(month)
    folder.mkdir(parents=True, exist_ok=True)
    price_cols = [c for c in ["open", "high", "low", "close", "adj_close", "volume"] if c in view]
    view[price_cols].to_csv(folder / "prices.csv")
    view.to_csv(folder / "analysis.csv")
    big_moves(view, events, threshold).to_csv(folder / "big_moves.csv")
    plot(view, events, folder / "chart.png", f"{ticker} {month.strftime('%B %Y')}: daily close and daily % change")

    row = summarize(month, ticker, full, view, threshold, today)
    try:
        from analytics import regime_for

        row["vol_regime"] = regime_for(ticker, str(month), warehouse_root or _warehouse_root(out_root))
    except Exception:  # regimes not computed yet for this warehouse
        row["vol_regime"] = None
    try:  # next month's volatility forecasts made at the end of this month (src/forecast.py)
        from forecast import MODELS, forecasts_for

        nxt = forecasts_for(ticker, str(month), warehouse_root or _warehouse_root(out_root))
    except Exception:  # forecasts not computed yet for this warehouse
        MODELS, nxt = ("naive", "garch", "ridge"), {}
    for m in MODELS:
        row[f"next_month_vol_{m}_pct"] = nxt.get(m)
    returns: dict[str, float] = {}
    if market is not None and not market.loc[month.start_time : month.end_time].empty:
        upto = market.loc[: month.end_time]
        relative_performance(upto, benches=[market_bench, sector]).loc[month.start_time :].to_csv(
            folder / "relative.csv"
        )
        if event_list is not None and not event_list.empty:
            study = event_study(upto, event_list)
            if not study.empty:
                day0 = pd.to_datetime(study["day0"])
                study[(day0 >= month.start_time) & (day0 <= month.end_time)].to_csv(
                    folder / "event_study.csv", index=False
                )
        fields, returns = market_stats(month, market, sector, market_bench)
        row.update(fields)
    (folder / "summary.json").write_text(json.dumps({**row, "returns": returns}, indent=2) + "\n")
    upsert_summary(row, out_root / "monthly_summary.csv", returns, warehouse_root or _warehouse_root(out_root))
    status = "" if row["complete"] else " (month to date)"
    print(
        f"{ticker} {month}{status}: {row['month_return_pct']:+.2f}%, "
        f"{row['big_move_days']} big move days, saved to {folder}"
    )
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--month", help="YYYY-MM, 'current' or 'previous'")
    p.add_argument("--from", dest="start", help="First month of a range, YYYY-MM")
    p.add_argument("--to", dest="end", help="Last month of a range, YYYY-MM (default: current)")
    p.add_argument("--ticker", help="Ticker in config.yaml (default: default_ticker)")
    p.add_argument("--threshold", type=float, default=None, help="Big move cutoff in percent")
    p.add_argument("--prices-file", help="Use a local CSV instead of downloading")
    p.add_argument("--market-file", help="Saved closes (the ticker's market_closes.csv) instead of downloading")
    p.add_argument("--no-market", action="store_true", help="Skip the peer comparison and event study")
    args = p.parse_args()
    cfg = config.get(args.ticker)
    run(cfg, args.month, args.start, args.end, args.threshold, args.prices_file, args.market_file, args.no_market)


def run(
    cfg,
    month: str | None = None,
    start: str | None = None,
    end: str | None = None,
    threshold: float | None = None,
    prices_file: str | None = None,
    market_file: str | None = None,
    no_market: bool = False,
) -> list[dict]:
    threshold = threshold if threshold is not None else config.threshold("big_move_pct")
    today = date.today()
    if month:
        months = [parse_month(month, today)]
    elif start:
        months = month_range(parse_month(start, today), parse_month(end or "current", today))
    else:
        raise SystemExit("give --month or --from")

    # One download covers the whole range, so backfills don't hit the data source once per month
    fetch_start = months[0].start_time.date() - timedelta(days=WARMUP_DAYS)
    fetch_end = min(months[-1].end_time.date(), today) + timedelta(days=1)
    prices = load_prices(prices_file, cfg.symbol, fetch_start, fetch_end)
    events = load_events(cfg.events)
    filings_csv = cfg.path("filings.csv")

    market, event_list = None, None
    if not no_market:
        try:
            if market_file:
                from market_data import load_closes

                market = load_closes(Path(market_file))
            elif not prices_file:
                from market_data import fetch_closes

                m_start = months[0].start_time.date() - timedelta(days=MARKET_WARMUP_DAYS)
                market = fetch_closes(m_start.isoformat(), fetch_end.isoformat(), cfg.market_tickers)
            if market is not None:
                market = market[[t for t in cfg.market_tickers if t in market.columns]]
            event_list = load_event_list(cfg.events, cfg.path("filings.csv"))
        except (Exception, SystemExit) as e:  # the core monthly analysis still runs without peers
            print(f"Peer data unavailable, skipping relative performance and event study: {e}")
            market = None

    # Quality gate: stop before writing anything if the downloaded data looks wrong. The outlier check
    # needs 20 sessions of history, so it can't judge the first weeks of this download; the daily
    # quality check over the full warehouse history covers those.
    import quality

    gate_closes = market if market is not None else pd.DataFrame()
    gate_events = quality.with_earnings(
        events if events is not None else pd.DataFrame(columns=["date", "short"]),
        pd.read_csv(filings_csv, dtype={"items": str}) if filings_csv.exists() else None,
    )
    issues = quality.run_checks(
        prices.dropna(subset=["close"]),
        gate_closes,
        gate_events,
        stock=cfg.symbol,
        sector=cfg.sector,
        check_stale_feed=False,
    )
    if any(i.severity == "error" for i in issues):
        cfg.ensure_dirs()
        report_md = cfg.path("quality_report.md")
        quality.write_report(issues, cfg.path("quality_report.json"), report_md)
        print(report_md.read_text())
        raise SystemExit(f"Data quality checks failed for {cfg.symbol}; nothing was saved. See {report_md}")

    rows = []
    for m in months:
        row = run_month(
            m,
            cfg.symbol,
            prices,
            events,
            threshold,
            out_root=cfg.data_dir,
            today=today,
            market=market,
            event_list=event_list,
            sector=cfg.sector,
            market_bench=cfg.market_benchmark,
        )
        if row:
            rows.append(row)
    print(f"Summary table: {cfg.path('monthly_summary.csv')}")
    return rows


if __name__ == "__main__":
    main()
