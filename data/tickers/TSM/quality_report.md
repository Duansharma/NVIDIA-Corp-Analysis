# Data quality report

**Status: PASS** (0 errors, 2 warnings)

| Table | Rows | First | Last |
|---|---|---|---|
| prices | 491 | 2025-01-02 | 2026-12-16 |
| market_closes | 2252 | 2018-01-02 | 2026-12-16 |

| Severity | Check | Ticker | Date | Detail |
|---|---|---|---|---|
| warning | outlier_move | NVDA (market_closes) | 2026-11-23 | +31.5% (z 12), explained: sector moved +15.0% |
| warning | stale_close | TSM (market_closes) | 2018-04-25 | close stuck at 31.1539 for 3 sessions (acknowledged: Yahoo's adjusted close repeats for 3 sessions in April 2018; history this old only feeds the volatility regimes and forecasts) |
