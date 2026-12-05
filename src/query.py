"""Run SQL against the warehouse with DuckDB. Every table in data/warehouse/ is available as a view.

Usage:
    python src/query.py                         # run the example queries below
    python src/query.py --list                  # list the examples
    python src/query.py --example lagging_months --ticker AMD
    python src/query.py --sql "SELECT month, month_return_pct FROM monthly_summary ORDER BY month DESC LIMIT 5"
"""

import argparse

import pandas as pd

import config
import warehouse

# {ticker}, {sector} and {market} are filled in from config.yaml for the chosen ticker
EXAMPLES = {
    "biggest_reactions": (
        "News events ranked by how much of the day 0 move was specific to the stock (abnormal vs sector)",
        """
        SELECT day0, label, round(stock_0d_pct, 2) AS stock_pct,
               round(abn_vs_{sector}_0d_pct, 2) AS stock_specific_pct,
               round(stock_0d_pct - abn_vs_{sector}_0d_pct, 2) AS sector_pct
        FROM event_study
        WHERE ticker = '{ticker}' AND kind = 'news'
        ORDER BY abs(abn_vs_{sector}_0d_pct) DESC
        """,
    ),
    "lagging_months": (
        "Months where the stock trailed its sector by more than 5 points",
        """
        SELECT month, month_return_pct AS stock_pct, sector_return_pct AS sector_pct,
               stock_minus_sector_pct AS gap_pct, beta_vs_market
        FROM monthly_summary
        WHERE ticker = '{ticker}' AND stock_minus_sector_pct < -5
        ORDER BY stock_minus_sector_pct
        """,
    ),
    "earnings_reactions": (
        "Next day reaction to every earnings 8-K, joined to the filing's acceptance time",
        """
        SELECT f.filing_date, f.accepted_time_et, e.day0,
               round(e.stock_0d_pct, 2) AS stock_pct, round(e.abn_vs_{sector}_0d_pct, 2) AS abnormal_pct
        FROM filings f
        JOIN event_study e ON e.ticker = f.ticker AND e.kind = 'filing' AND e.event_date = f.filing_date
        WHERE f.ticker = '{ticker}' AND f.items LIKE '%2.02%'
        ORDER BY f.filing_date
        """,
    ),
    "peer_months": (
        "Every comparison symbol's monthly return next to the stock's, from monthly_returns",
        """
        PIVOT (
            SELECT r.month, r.symbol, r.return_pct FROM monthly_returns r WHERE r.ticker = '{ticker}'
            UNION ALL
            SELECT month, '{ticker}', month_return_pct FROM monthly_summary WHERE ticker = '{ticker}'
        ) ON symbol USING first(return_pct)
        ORDER BY month DESC LIMIT 6
        """,
    ),
    "monthly_from_daily": (
        "Monthly returns for every ticker, computed in SQL straight from daily closes",
        """
        WITH month_end AS (
            SELECT ticker, date_trunc('month', date) AS month, arg_max(close, date) AS close
            FROM market_closes GROUP BY ALL
        )
        SELECT strftime(month, '%Y-%m') AS month, ticker,
               round((close / lag(close) OVER (PARTITION BY ticker ORDER BY month) - 1) * 100, 2) AS return_pct
        FROM month_end
        QUALIFY month >= DATE '2026-09-01'
        ORDER BY month, ticker
        """,
    ),
    "worst_days": (
        "The 10 worst days for the stock, with the market and sector on the same day",
        """
        WITH r AS (
            SELECT date, ticker, close / lag(close) OVER (PARTITION BY ticker ORDER BY date) - 1 AS ret
            FROM market_closes
        )
        PIVOT (SELECT date, ticker, round(ret * 100, 2) AS ret FROM r WHERE ret IS NOT NULL)
        ON ticker IN ('{ticker}', '{sector}', '{market}') USING first(ret)
        ORDER BY "{ticker}" LIMIT 10
        """,
    ),
}


def fill(sql: str, cfg) -> str:
    return sql.replace("{ticker}", cfg.symbol).replace("{sector}", cfg.sector).replace("{market}", cfg.market_benchmark)


def run(sql: str) -> pd.DataFrame:
    with warehouse.connect() as con:
        return con.execute(sql).df()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sql")
    p.add_argument("--example", choices=list(EXAMPLES))
    p.add_argument("--list", action="store_true")
    p.add_argument("--ticker", help="Ticker the examples are about (default: default_ticker)")
    args = p.parse_args()
    cfg = config.get(args.ticker)
    pd.set_option("display.width", 200)

    if args.list:
        for name, (desc, _) in EXAMPLES.items():
            print(f"{name}: {desc}")
    elif args.sql:
        print(run(args.sql).to_string(index=False))
    else:
        for name in [args.example] if args.example else EXAMPLES:
            desc, sql = EXAMPLES[name]
            print(f"\n== {name}: {desc}")
            print(run(fill(sql, cfg)).to_string(index=False))


if __name__ == "__main__":
    main()
