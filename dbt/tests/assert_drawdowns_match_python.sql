-- The same drawdown episodes as Python: same peaks, troughs, recoveries and day counts. For tickers
-- outside `tracked` (refreshed monthly) only episodes that recovered before this month are compared,
-- and only by dates and depth: the daily run refreshes their dividend adjusted closes as peers, so after
-- an ex-dividend day every old close shifts by the same factor until the monthly run catches up.
{% set tol = var('pct_tolerance') %}
select coalesce(s.ticker, p.ticker) as ticker, coalesce(s.peak_date, cast(p.peak_date as date)) as peak_date,
       s.depth_pct, p.depth_pct as python_depth
from (select s.*, t.tracked from {{ ref('mart_drawdowns') }} s join {{ ref('tickers') }} t using (ticker)
      where (t.tracked or s.recovery_date < date_trunc('month', current_date))
        and ({{ var('compare_current_month') }} or s.status = 'recovered')) s
full outer join (select p.* from {{ source('warehouse', 'drawdowns') }} p join {{ ref('tickers') }} t using (ticker)
                 where (t.tracked or cast(p.recovery_date as date) < date_trunc('month', current_date))
                   and ({{ var('compare_current_month') }} or p.status = 'recovered')) p
  on p.ticker = s.ticker and cast(p.peak_date as date) = s.peak_date
where s.ticker is null or p.ticker is null
   or s.trough_date <> cast(p.trough_date as date)
   or s.recovery_date is distinct from cast(p.recovery_date as date)
   or s.status <> p.status
   or s.days_to_trough <> p.days_to_trough
   or s.days_to_recover is distinct from p.days_to_recover
   or s.total_days <> p.total_days
   or abs(s.depth_pct - p.depth_pct) > {{ tol }}
   or (s.tracked and abs(s.peak_close - p.peak_close) > 0.01)
   or (s.tracked and abs(s.trough_close - p.trough_close) > 0.01)
