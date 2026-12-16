-- Same months, regimes and completeness as the Python table, numbers within rounding. Tickers
-- outside `tracked` are refreshed monthly, so their unfinished month and the forward returns that
-- depend on it are left out.
{% set tol = var('pct_tolerance') %}
select coalesce(s.ticker, p.ticker) as ticker, coalesce(s.month, p.month) as month, s.regime, p.regime as python_regime
from (select s.* from {{ ref('mart_volatility_regimes') }} s join {{ ref('tickers') }} t using (ticker)
      where (t.tracked or s.month < strftime(current_date - interval 1 month, '%Y-%m'))
        and ({{ var('compare_current_month') }} or s.month < strftime(current_date, '%Y-%m'))) s
full outer join (select p.* from {{ source('warehouse', 'volatility_regimes') }} p join {{ ref('tickers') }} t using (ticker)
                 where (t.tracked or p.month < strftime(current_date - interval 1 month, '%Y-%m'))
                   and ({{ var('compare_current_month') }} or p.month < strftime(current_date, '%Y-%m'))) p
  on p.ticker = s.ticker and p.month = s.month
where s.ticker is null or p.ticker is null
   or s.regime is distinct from p.regime
   or s.complete <> p.complete
   or s.trading_days <> p.trading_days
   {% for c in ['realized_vol_annual_pct', 'return_pct'] %}
   or abs(s.{{ c }} - p.{{ c }}) > {{ tol }}
   or (s.{{ c }} is null) <> (p.{{ c }} is null)
   {% endfor %}
   or (s.month < strftime(current_date - interval 4 month, '%Y-%m')
       and (abs(s.next_1m_return_pct - p.next_1m_return_pct) > {{ tol }}
            or abs(s.next_3m_return_pct - p.next_3m_return_pct) > {{ tol }}
            or (s.next_3m_return_pct is null) <> (p.next_3m_return_pct is null)))
