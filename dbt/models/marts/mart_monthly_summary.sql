-- The monthly summary rebuilt in SQL. Stock figures use the raw closes in prices; the comparison
-- with the sector and the market uses adjusted closes, the same split the Python pipeline makes.
with bars as (
    select *, strftime(date, '%Y-%m') as month,
           max(close) over (partition by ticker, strftime(date, '%Y-%m') order by date
                            rows between unbounded preceding and current row) as month_high,
           max(daily_pct) over (partition by ticker, strftime(date, '%Y-%m')) as month_best,
           min(daily_pct) over (partition by ticker, strftime(date, '%Y-%m')) as month_worst
    from {{ ref('stg_prices') }}
),

month_bars as (
    select
        ticker, month,
        count(*)                                                           as trading_days,
        arg_max(close, date)                                               as end_price,
        arg_min(close, date)                                               as first_close,
        min(date)                                                          as first_date,
        max(close)                                                         as high_close,
        min(close)                                                         as low_close,
        min((close / month_high - 1) * 100)                                as max_drawdown_pct,
        max(daily_pct)                                                     as best_day_pct,
        min(daily_pct)                                                     as worst_day_pct,
        -- first day on a tie, like pandas idxmax and idxmin
        min(date) filter (where daily_pct = month_best)                    as best_day,
        min(date) filter (where daily_pct = month_worst)                   as worst_day,
        avg(abs(daily_pct))                                                as avg_abs_daily_move_pct,
        stddev_samp(daily_pct / 100) * sqrt(252) * 100                     as realized_vol_annual_pct,
        count(*) filter (where abs(daily_pct) >= {{ var('big_move_pct') }}) as big_move_days,
        sum(volume)                                                        as total_volume
    from bars
    group by ticker, month
),

with_start as (
    select m.*,
           exists (select 1 from {{ ref('stg_prices') }} p where p.ticker = m.ticker and p.date < m.first_date)
               as has_prior_close,
           coalesce((select arg_max(p.close, p.date) from {{ ref('stg_prices') }} p
                     where p.ticker = m.ticker and p.date < m.first_date), m.first_close) as start_price
    from month_bars m
),

-- the comparison: one return per symbol and month from adjusted closes
symbol_months as (
    select symbol, strftime(date, '%Y-%m') as month, min(date) as first_date,
           arg_max(close, date) as end_close, arg_min(close, date) as first_close
    from {{ ref('stg_market_closes') }}
    group by 1, 2
),

symbol_returns as (
    select s.symbol, s.month,
           (s.end_close / coalesce((select arg_max(c.close, c.date) from {{ ref('stg_market_closes') }} c
                                    where c.symbol = s.symbol and c.date < s.first_date), s.first_close) - 1) * 100
               as return_pct
    from symbol_months s
),

-- beta and correlation against the market on days all three series trade
paired as (
    select t.ticker, strftime(s.date, '%Y-%m') as month, s.daily_pct as stock_ret, m.daily_pct as market_ret
    from {{ ref('tickers') }} t
    join {{ ref('stg_market_closes') }} s on s.symbol = t.ticker
    join {{ ref('stg_market_closes') }} m on m.symbol = t.market and m.date = s.date
    join {{ ref('stg_market_closes') }} x on x.symbol = t.sector and x.date = s.date
),

risk as (
    select ticker, month,
           case when count(*) > 2 then covar_samp(stock_ret, market_ret) / var_samp(market_ret) end as beta_vs_market,
           case when count(*) > 2 then corr(stock_ret, market_ret) end                           as corr_vs_market
    from paired group by 1, 2
)

select
    w.ticker,
    w.month,
    last_day(cast(w.month || '-01' as date)) < current_date                as complete,
    w.trading_days,
    w.has_prior_close,
    w.start_price,
    w.end_price,
    (w.end_price / w.start_price - 1) * 100                                as month_return_pct,
    w.high_close, w.low_close, w.max_drawdown_pct,
    w.best_day, w.best_day_pct, w.worst_day, w.worst_day_pct,
    w.avg_abs_daily_move_pct, w.realized_vol_annual_pct, w.big_move_days, w.total_volume,
    t.sector,
    sec.return_pct                                                         as sector_return_pct,
    mkt.return_pct                                                         as market_return_pct,
    stk.return_pct - sec.return_pct                                        as stock_minus_sector_pct,
    stk.return_pct - mkt.return_pct                                        as stock_minus_market_pct,
    r.beta_vs_market,
    r.corr_vs_market,
    v.regime                                                               as vol_regime
from with_start w
join {{ ref('tickers') }} t on t.ticker = w.ticker
left join symbol_returns stk on stk.symbol = w.ticker and stk.month = w.month
left join symbol_returns sec on sec.symbol = t.sector and sec.month = w.month
left join symbol_returns mkt on mkt.symbol = t.market and mkt.month = w.month
left join risk r on r.ticker = w.ticker and r.month = w.month
left join {{ ref('mart_volatility_regimes') }} v on v.ticker = w.ticker and v.month = w.month
