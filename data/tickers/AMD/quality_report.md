# Data quality report

**Status: PASS** (0 errors, 6 warnings)

| Table | Rows | First | Last |
|---|---|---|---|
| prices | 483 | 2025-01-02 | 2026-12-04 |
| market_closes | 2244 | 2018-01-02 | 2026-12-04 |

| Severity | Check | Ticker | Date | Detail |
|---|---|---|---|---|
| warning | outlier_move | AVGO (market_closes) | 2024-12-13 | +24.4% (z 11) with no event on record and no sector move; add it to the ticker's events file (config.yaml) if it is real |
| warning | outlier_move | AMD | 2025-04-09 | +23.8% (z 10), explained: sector moved +17.2% |
| warning | outlier_move | AMD (market_closes) | 2025-04-09 | +23.8% (z 10), explained: sector moved +17.2% |
| warning | outlier_move | AMD | 2025-10-06 | +23.7% (z 10), explained: event on record |
| warning | outlier_move | AMD (market_closes) | 2025-10-06 | +23.7% (z 10), explained: event on record |
| warning | outlier_move | NVDA (market_closes) | 2026-11-23 | +31.5% (z 12), explained: sector moved +15.0% |
