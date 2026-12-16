-- Daily returns compounded over each month must give the monthly return Python stores for every
-- comparison symbol (the stock, its sector ETF, the market and its peers). Untracked tickers'
-- tables are refreshed monthly, so their unfinished month is left out.
with compounded as (
    select symbol, strftime(date, '%Y-%m') as month,
           (exp(sum(ln(1 + daily_pct / 100))) - 1) * 100 as return_pct
    from {{ ref('stg_market_closes') }}
    where daily_pct is not null
    group by 1, 2
)
select p.ticker, p.month, p.symbol, p.return_pct as python_return, c.return_pct as sql_return
from {{ source('warehouse', 'monthly_returns') }} p
join {{ ref('tickers') }} t on t.ticker = p.ticker
left join compounded c on c.symbol = p.symbol and c.month = p.month
where (t.tracked or p.month < strftime(current_date, '%Y-%m'))
  and ({{ var('compare_current_month') }} or p.month < strftime(current_date, '%Y-%m'))
  and (c.return_pct is null or abs(c.return_pct - p.return_pct) > {{ var('pct_tolerance') }})
