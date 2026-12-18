"""Run the whole pipeline for one or more tickers from config.yaml.

    daily     prices, SEC filings, market closes, relative performance, event study, volatility
              regimes and forecasts, drawdowns, earnings reactions, charts, the current month's folder,
              unexplained big moves, then the data quality checks
    monthly   a month or a range of months, plus a full refresh of relative performance, the
              event study and the analytics

Usage:
    python src/pipeline.py daily                         # every ticker in `tracked`
    python src/pipeline.py daily --tickers AMD AVGO
    python src/pipeline.py monthly --month previous
    python src/pipeline.py monthly --from 2025-01 --to 2026-11 --tickers AMD

Exits with code 1 if any ticker fails its quality checks. Its quality_report.md says why, and
nothing from a failed ticker is meant to be committed.
"""

import argparse
import os
from datetime import date, timedelta

import analytics
import analyze
import compare
import config
import event_study
import fetch_filings
import fetch_prices
import forecast
import intraday
import quality
import run_month
import sector
import unexplained
import warehouse
from market_data import fetch_closes, save_closes


def refresh_market(cfg):
    closes = save_closes(fetch_closes(config.settings()["history_start"], tickers=cfg.market_tickers), cfg)
    compare.run(cfg, closes)
    event_study.run(cfg, closes)
    return closes


def _gated(step):
    """A quality gate inside a step raises SystemExit; report it as this ticker's failure."""

    def wrapper(cfg, *args, **kwargs):
        try:
            return step(cfg, *args, **kwargs)
        except SystemExit as e:
            print(f"{cfg.symbol} stopped: {e}")
            return "fail"

    wrapper.__name__, wrapper.__doc__ = step.__name__, step.__doc__
    return wrapper


@_gated
def daily(cfg) -> str:
    print(f"\n===== {cfg.symbol} ({cfg.name}) daily =====")
    cfg.ensure_dirs()
    warehouse.sync_events(cfg)
    prices = fetch_prices.run(cfg)
    if os.environ.get("SEC_USER_AGENT") and cfg.cik:
        fetch_filings.run(cfg)
    else:
        print("SEC_USER_AGENT not set or no cik: skipping filings")
    refresh_market(cfg)
    analytics.run(cfg)
    forecast.run(cfg)
    analyze.run(cfg, prices, since=(date.today() - timedelta(days=120)).isoformat())
    try:  # intraday bars are a bonus: a Yahoo hiccup here shouldn't fail the day
        intraday.run(cfg)
        intraday.run_probe(cfg.symbol, cfg.path("intraday_coverage.json"))
    except Exception as e:
        print(f"{cfg.symbol}: intraday step skipped: {type(e).__name__}: {e}")
    run_month.run(cfg, month="current", market_file=str(cfg.path("market_closes.csv")))
    warehouse.export_csvs(cfg)
    unexplained.run(cfg)
    report = quality.run(cfg)
    print(
        f"{cfg.symbol} quality: {report['status'].upper()} ({report['errors']} errors, {report['warnings']} warnings)"
    )
    return report["status"]


@_gated
def monthly(cfg, month=None, start=None, end=None) -> str:
    print(f"\n===== {cfg.symbol} ({cfg.name}) monthly =====")
    cfg.ensure_dirs()
    warehouse.sync_events(cfg)
    fetch_prices.run(cfg)  # daily bars, so a ticker only the monthly run covers still gets a dashboard page
    if os.environ.get("SEC_USER_AGENT") and cfg.cik:
        fetch_filings.run(cfg)  # earnings history for the analytics
    refresh_market(cfg)
    analytics.run(cfg)
    forecast.run(cfg)
    run_month.run(cfg, month=month, start=start, end=end)
    warehouse.export_csvs(cfg)
    report = quality.run(cfg, check_stale_feed=False)
    print(
        f"{cfg.symbol} quality: {report['status'].upper()} ({report['errors']} errors, {report['warnings']} warnings)"
    )
    return report["status"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["daily", "monthly"])
    p.add_argument("--tickers", nargs="*", help="Tickers from config.yaml (default: tracked)")
    p.add_argument("--month")
    p.add_argument("--from", dest="start")
    p.add_argument("--to", dest="end")
    args = p.parse_args()

    tickers = [t.upper() for t in (args.tickers or config.tracked())]
    results = {}
    for t in tickers:
        cfg = config.get(t)
        if args.command == "daily":
            results[t] = daily(cfg)
        else:
            results[t] = monthly(cfg, args.month, args.start, args.end)

    if args.command == "monthly":
        # the chip sector against NVIDIA, for the month asked for or else the last complete one
        month = args.month if args.month and len(args.month) == 7 and args.month[4] == "-" else None
        try:
            sector.run(month)
        except Exception as e:  # a comparison across tickers shouldn't fail a ticker's run
            print(f"sector comparison skipped: {e}")

    print("\n===== summary =====")
    for t, status in results.items():
        print(f"{t}: {status.upper()}")
    if any(s == "fail" for s in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
