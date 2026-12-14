-- Sanity check on the joins: a day can't be a big move for the stock without a stock return.
select * from {{ ref('fct_daily_returns') }} where is_big_move and daily_pct is null
