# Data quality report

**Status: PASS** (0 errors, 2 warnings)

| Table | Rows | First | Last |
|---|---|---|---|
| prices | 491 | 2025-01-02 | 2026-12-16 |
| market_closes | 2252 | 2018-01-02 | 2026-12-16 |

| Severity | Check | Ticker | Date | Detail |
|---|---|---|---|---|
| warning | outlier_move | QCOM (market_closes) | 2019-04-16 | +23.2% (z 20), explained: event on record |
| warning | outlier_move | NVDA (market_closes) | 2026-11-23 | +31.5% (z 12), explained: sector moved +15.0% |
