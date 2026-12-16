"""Write the dbt seeds that come from config.yaml and the NYSE calendar.

    seeds/tickers.csv       ticker, sector, market benchmark and whether the daily run covers it
    seeds/nyse_months.csv   first and last NYSE session of each month from 2018 on

The calendar only runs about a year ahead, so the daily workflow reruns this before dbt build.
The last, partly covered month is left out.
"""

from pathlib import Path

import exchange_calendars as xc
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    tracked = set(cfg.get("tracked") or [cfg["default_ticker"]])
    tickers = pd.DataFrame(
        [
            {
                "ticker": t,
                "sector": v["sector"],
                "market": cfg["market_benchmark"],
                "tracked": str(t in tracked).lower(),
            }
            for t, v in cfg["tickers"].items()
        ]
    )
    tickers.to_csv(HERE / "seeds" / "tickers.csv", index=False)

    cal = xc.get_calendar("XNYS")
    s = pd.Series(cal.sessions_in_range("2018-01-01", cal.last_session))
    months = (
        pd.DataFrame({"session": s.dt.date, "month": s.dt.to_period("M").astype(str)})
        .groupby("month")["session"]
        .agg(first_session="min", last_session="max", sessions="count")
        .reset_index()
    )
    months = months.iloc[:-1]  # the calendar's last month is cut off
    months.to_csv(HERE / "seeds" / "nyse_months.csv", index=False)
    print(f"seeds: {len(tickers)} tickers, NYSE months {months['month'].iloc[0]} to {months['month'].iloc[-1]}")


if __name__ == "__main__":
    main()
