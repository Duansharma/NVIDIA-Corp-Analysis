select accession, ticker, cast(filing_date as date) as filing_date, accepted_time_et,
       cast(after_close as boolean) as after_close, form, items, item_names, description, url
from {{ source('warehouse', 'filings') }}
