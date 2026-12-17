# Data quality report

**Status: PASS** (0 errors, 5 warnings)

| Table | Rows | First | Last |
|---|---|---|---|
| prices | 491 | 2025-01-02 | 2026-12-16 |
| market_closes | 2252 | 2018-01-02 | 2026-12-16 |

| Severity | Check | Ticker | Date | Detail |
|---|---|---|---|---|
| warning | outlier_move | INTC (market_closes) | 2020-07-24 | -16.2% (z -10), explained: event on record |
| warning | outlier_move | INTC (market_closes) | 2024-08-02 | -26.1% (z -16), explained: event on record |
| warning | outlier_move | INTC | 2025-09-18 | +22.8% (z 10), explained: event on record |
| warning | outlier_move | INTC (market_closes) | 2025-09-18 | +22.8% (z 10), explained: event on record |
| warning | outlier_move | NVDA (market_closes) | 2026-11-23 | +31.5% (z 12), explained: sector moved +15.0% |
