`cdr_lite.sensitivities` takes `covering_salty_from`, for a run whose salinity is written as longer means than its sensitivities.
* A silent cell-record of an averaged window that no salinity record has as its own takes the shortest mean that covers it.
* `cdr_sensitivity.silent_salty_covering` counts those with that surface salinity or more; `silent_salty` then counts only those with a record of their own window.
* The table's `cell` rows gain `covering_records` and `highest_covering_salinity`.
