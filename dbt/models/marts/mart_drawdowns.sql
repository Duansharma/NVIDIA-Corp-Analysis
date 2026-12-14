-- Peak to recovery episodes at least drawdown_min_pct deep, on adjusted closes.
-- A day is a new peak when it closes at or above every earlier close. Each peak starts a group;
-- a group with more than one day is a drawdown, its first lowest close is the trough, and the first
-- day of the next group is the recovery. A drawdown with no next group is still open.
with days as (
    select ticker, date, close,
           row_number() over w as n,
           coalesce(close >= max(close) over (w rows between unbounded preceding and 1 preceding), true) as is_peak
    from {{ ref('fct_daily_returns') }}
    window w as (partition by ticker order by date)
),

grouped as (
    select *, sum(case when is_peak then 1 else 0 end) over (partition by ticker order by date) as grp
    from days
),

episodes as (
    select
        ticker, grp,
        min(n)                                       as peak_n,
        arg_min(date, n)                             as peak_date,
        arg_min(close, n)                            as peak_close,
        min(close)                                   as trough_close,
        count(*)                                     as days_in_group
    from grouped
    group by ticker, grp
    having count(*) > 1
),

troughs as (
    select e.*,
           (select min(g.n) from grouped g
            where g.ticker = e.ticker and g.grp = e.grp and g.close = e.trough_close) as trough_n
    from episodes e
),

dated as (
    select t.*,
           (select g.date from grouped g where g.ticker = t.ticker and g.n = t.trough_n)       as trough_date,
           (select min(g.n) from grouped g where g.ticker = t.ticker and g.grp = t.grp + 1)    as recover_n,
           (select max(g.n) from grouped g where g.ticker = t.ticker)                          as last_n
    from troughs t
)

select
    ticker,
    peak_date,
    peak_close,
    trough_date,
    trough_close,
    (trough_close / peak_close - 1) * 100                                       as depth_pct,
    trough_n - peak_n                                                           as days_to_trough,
    (select g.date from grouped g where g.ticker = d.ticker and g.n = d.recover_n) as recovery_date,
    recover_n - trough_n                                                        as days_to_recover,
    coalesce(recover_n, last_n) - peak_n                                        as total_days,
    case when recover_n is null then 'open' else 'recovered' end                as status
from dated d
where round((trough_close / peak_close - 1) * 100, 6) <= -{{ var('drawdown_min_pct') }}
