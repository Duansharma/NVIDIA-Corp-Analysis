-- One row per tracked stock and trading day since 2018, on dividend adjusted closes: the stock's
-- daily return next to its sector ETF and the market, plus its running high and drawdown.
with stock as (
    select t.ticker, t.sector, t.market, c.date, c.close, c.daily_pct
    from {{ ref('stg_market_closes') }} c
    join {{ ref('tickers') }} t on t.ticker = c.symbol
),

joined as (
    select
        s.ticker,
        s.date,
        s.close,
        s.daily_pct,
        sec.daily_pct                                  as sector_daily_pct,
        mkt.daily_pct                                  as market_daily_pct,
        s.daily_pct - sec.daily_pct                    as vs_sector_pct,
        max(s.close) over (partition by s.ticker order by s.date
                           rows between unbounded preceding and current row) as running_high
    from stock s
    left join {{ ref('stg_market_closes') }} sec on sec.symbol = s.sector and sec.date = s.date
    left join {{ ref('stg_market_closes') }} mkt on mkt.symbol = s.market and mkt.date = s.date
)

select
    *,
    (close / running_high - 1) * 100                       as drawdown_pct,
    abs(daily_pct) >= {{ var('big_move_pct') }}            as is_big_move,
    strftime(date, '%Y-%m')                                as month
from joined
