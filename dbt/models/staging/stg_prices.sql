-- Daily bars for each tracked stock, with the daily return computed over the full series so the
-- first day of a month is measured against the previous month's last close.
select
    ticker,
    cast(date as date)                                                   as date,
    open, high, low, close, adj_close, volume,
    (close / lag(close) over (partition by ticker order by date) - 1) * 100 as daily_pct
from {{ source('warehouse', 'prices') }}
