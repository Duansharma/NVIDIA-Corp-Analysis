"""Run SQL against the warehouse with DuckDB. Every table in data/warehouse/ is available as a view.

Usage:
    python src/query.py                         # run the example queries below
    python src/query.py --list                  # list the examples
    python src/query.py --example lagging_months
    python src/query.py --sql "SELECT month, month_return_pct FROM monthly_summary ORDER BY month DESC LIMIT 5"
"""

import argparse

import pandas as pd

import warehouse

EXAMPLES = {
    "biggest_reactions": (
        "News events ranked by how much of the day 0 move was NVIDIA specific (abnormal vs SMH)",
        """
        SELECT day0, label, round(nvda_0d_pct, 2) AS nvda_pct,
               round(abn_vs_SMH_0d_pct, 2) AS nvidia_specific_pct,
               round(nvda_0d_pct - abn_vs_SMH_0d_pct, 2) AS sector_pct
        FROM event_study
        WHERE kind = 'news'
        ORDER BY abs(abn_vs_SMH_0d_pct) DESC
        """,
    ),
    "lagging_months": (
        "Months where NVDA trailed the chip sector by more than 5 points",
        """
        SELECT month, month_return_pct AS nvda_pct, SMH_return_pct AS smh_pct,
               nvda_minus_SMH_pct AS gap_pct, beta_vs_SPY
        FROM monthly_summary
        WHERE nvda_minus_SMH_pct < -5
        ORDER BY nvda_minus_SMH_pct
        """,
    ),
    "earnings_reactions": (
        "Next day reaction to every earnings 8-K, joined to the filing's acceptance time",
        """
        SELECT f.filing_date, f.accepted_time_et, e.day0,
               round(e.nvda_0d_pct, 2) AS nvda_pct, round(e.abn_vs_SMH_0d_pct, 2) AS abnormal_pct
        FROM filings f
        JOIN event_study e ON e.kind = 'filing' AND e.event_date = f.filing_date
        WHERE f.items LIKE '%2.02%'
        ORDER BY f.filing_date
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
        "The 10 worst NVDA days, with the S&P 500 and chip sector on the same day",
        """
        WITH r AS (
            SELECT date, ticker, close / lag(close) OVER (PARTITION BY ticker ORDER BY date) - 1 AS ret
            FROM market_closes
        )
        PIVOT (SELECT date, ticker, round(ret * 100, 2) AS ret FROM r WHERE ret IS NOT NULL)
        ON ticker IN ('NVDA', 'SMH', 'SPY') USING first(ret)
        ORDER BY NVDA LIMIT 10
        """,
    ),
}


def run(sql: str) -> pd.DataFrame:
    with warehouse.connect() as con:
        return con.execute(sql).df()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sql")
    p.add_argument("--example", choices=list(EXAMPLES))
    p.add_argument("--list", action="store_true")
    args = p.parse_args()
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
            print(run(sql).to_string(index=False))


if __name__ == "__main__":
    main()
