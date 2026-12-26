New command `ocean-metrics-checks compare A B`: do two `checks.json` files hold the same records?
* Records are matched by id, time, place, source and quantity, and compared by level, cause, value and message (exactly, or within `--rtol` or `--atol`); a side may be several files.
* Exit code 0 the same, 1 different, 2 could not be compared.
