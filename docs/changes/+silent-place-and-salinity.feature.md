`cdr_lite.sensitivities` takes `salinity_files`, `salty_from` and `points_left_out`, with `places`, to check where silent cells are and how salty their water is.
* `cdr_sensitivity.silent_outside_places` counts the silent cell-records outside every river place.
* `cdr_sensitivity.silent_salty` counts those whose surface salinity over their own window is `salty_from` or more.
* The table's `cell` rows give each cell's river place, distance and highest salinity.
