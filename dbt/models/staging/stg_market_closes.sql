-- Adjusted closes for every stock and benchmark, one row per symbol and day.
select
    ticker                                                                  as symbol,
    cast(date as date)                                                      as date,
    close,
    (close / lag(close) over (partition by ticker order by date) - 1) * 100 as daily_pct
from {{ source('warehouse', 'market_closes') }}
where close is not null
