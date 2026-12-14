select ticker, cast(date as date) as date, short, event, source, cast(after_close as boolean) as after_close
from {{ source('warehouse', 'events') }}
