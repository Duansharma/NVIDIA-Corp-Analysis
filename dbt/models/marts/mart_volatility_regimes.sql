-- Months labelled calm, normal or stressed by realized volatility of adjusted closes. The cutoffs
-- are the 33.3rd and 66.7th percentiles of complete months (linear interpolation, like numpy).
with months as (
    select
        ticker, month,
        count(*)                                        as trading_days,
        stddev_samp(daily_pct / 100) * sqrt(252) * 100  as realized_vol_annual_pct,
        arg_max(close, date)                            as month_close
    from {{ ref('fct_daily_returns') }}
    group by ticker, month
),

last_day_seen as (
    select ticker, max(date) as last_date from {{ ref('fct_daily_returns') }} group by ticker
),

labelled as (
    select
        m.ticker, m.month, m.trading_days, m.realized_vol_annual_pct,
        (m.month_close / lag(m.month_close) over (partition by m.ticker order by m.month) - 1) * 100 as return_pct,
        coalesce(n.last_session <= l.last_date, false)  as complete,
        row_number() over (partition by m.ticker order by m.month) as month_number
    from months m
    join last_day_seen l using (ticker)
    left join {{ ref('nyse_months') }} n on n.month = m.month
),

cutoffs as (
    select ticker,
           quantile_cont(realized_vol_annual_pct, {{ var('regime_low_pct') }})  as calm_below,
           quantile_cont(realized_vol_annual_pct, {{ var('regime_high_pct') }}) as stressed_above
    from labelled
    where complete and realized_vol_annual_pct is not null
    group by ticker
),

forward as (
    select
        l.*,
        lead(return_pct, 1) over w as r1, lead(return_pct, 2) over w as r2, lead(return_pct, 3) over w as r3,
        lead(complete, 1) over w   as c1, lead(complete, 3) over w   as c3
    from labelled l
    window w as (partition by ticker order by month)
)

select
    f.ticker,
    f.month,
    f.trading_days,
    f.realized_vol_annual_pct,
    f.return_pct,
    f.complete,
    case when f.realized_vol_annual_pct is null then null
         when f.realized_vol_annual_pct < c.calm_below then 'calm'
         when f.realized_vol_annual_pct > c.stressed_above then 'stressed'
         else 'normal' end                                                      as regime,
    case when coalesce(f.c1, false) then f.r1 end                               as next_1m_return_pct,
    case when coalesce(f.c3, false)
         then ((1 + f.r1 / 100) * (1 + f.r2 / 100) * (1 + f.r3 / 100) - 1) * 100 end as next_3m_return_pct,
    c.calm_below,
    c.stressed_above
from forward f
join cutoffs c using (ticker)
where f.month_number > 1          -- the first month has no prior close, so no return
