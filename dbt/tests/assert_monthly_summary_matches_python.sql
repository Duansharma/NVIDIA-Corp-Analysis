-- The SQL monthly summary must match the Python table: every month on both sides, the same counts
-- and days, and numbers within rounding. Tickers outside `tracked` are only refreshed by the monthly
-- run, so for them only complete months are compared; a ticker's first month is skipped (see
-- has_prior_close).
{% set tol = var('pct_tolerance') %}
select coalesce(s.ticker, p.ticker) as ticker, coalesce(s.month, p.month) as month,
       s.month_return_pct as sql_return, p.month_return_pct as python_return
from (select s.* from {{ ref('mart_monthly_summary') }} s join {{ ref('tickers') }} t using (ticker)
      where s.has_prior_close and (t.tracked or s.complete)
        and ({{ var('compare_current_month') }} or s.month < strftime(current_date, '%Y-%m'))) s
full outer join (select p.* from {{ source('warehouse', 'monthly_summary') }} p join {{ ref('tickers') }} t using (ticker)
                 where (t.tracked or p.complete)
                   and ({{ var('compare_current_month') }} or p.month < strftime(current_date, '%Y-%m'))
                   and p.month > (select min(strftime(date, '%Y-%m')) from {{ ref('stg_prices') }} f where f.ticker = p.ticker)) p
  on p.ticker = s.ticker and p.month = s.month
where s.ticker is null or p.ticker is null
   or s.trading_days <> p.trading_days
   or s.big_move_days <> p.big_move_days
   or s.best_day <> cast(p.best_day as date)
   or s.worst_day <> cast(p.worst_day as date)
   or s.sector <> p.sector
   or s.vol_regime is distinct from p.vol_regime
   {% for c in ['start_price', 'end_price', 'month_return_pct', 'high_close', 'low_close', 'max_drawdown_pct',
                'best_day_pct', 'worst_day_pct', 'avg_abs_daily_move_pct', 'sector_return_pct',
                'market_return_pct', 'stock_minus_sector_pct', 'stock_minus_market_pct',
                'beta_vs_market', 'corr_vs_market'] %}
   or abs(s.{{ c }} - p.{{ c }}) > {{ tol }}
   or (s.{{ c }} is null) <> (p.{{ c }} is null)
   {% endfor %}
   or abs(s.realized_vol_annual_pct - p.realized_vol_annual_pct) > {{ var('vol_tolerance') }}
